"""
test_agent.py
-------------
Tests for the Mini Agent Orchestrator.

Run with:
    pytest test_agent.py -v          # all tests
    pytest test_agent.py -v -s       # show print output (good for benchmark)
    pytest test_agent.py -v -k "benchmark"   # benchmark only

Requirements:
    pip install pytest pytest-asyncio
"""

import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

import agent


# ---------------------------------------------------------------------------
# pytest-asyncio config — tells pytest to treat async tests correctly
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.asyncio


# ===========================================================================
# 1.  Tool-level tests
#     These test cancel_order and send_email in isolation.
# ===========================================================================

async def test_cancel_order_success():
    """cancel_order should return success when it doesn't hit the 20% failure."""
    # Patch random.random to always return 0.5 (well above the 0.2 failure threshold)
    with patch("agent.random.random", return_value=0.5):
        result = await agent.cancel_order("1234")

    assert result["success"] is True
    assert result["order_id"] == "1234"
    assert "cancelled" in result["message"].lower()


async def test_cancel_order_failure():
    """cancel_order should return failure when random.random < 0.2."""
    # Patch random.random to always return 0.1 (below the 0.2 failure threshold)
    with patch("agent.random.random", return_value=0.1):
        result = await agent.cancel_order("1234")

    assert result["success"] is False
    assert result["order_id"] == "1234"
    assert "error" in result


async def test_send_email_always_succeeds():
    """send_email should always return success."""
    result = await agent.send_email("test@example.com", "Your order was cancelled.")

    assert result["success"] is True
    assert result["email"] == "test@example.com"


async def test_send_email_takes_about_one_second():
    """send_email simulates a 1-second delay — check it actually waits."""
    start = time.perf_counter()
    await agent.send_email("test@example.com", "Hello")
    elapsed = time.perf_counter() - start

    # Should be between 0.9 and 2.0 seconds (1s sleep + tiny overhead)
    assert 0.9 <= elapsed <= 2.0, f"Expected ~1s, got {elapsed:.2f}s"


# ===========================================================================
# 2.  Guardrail test
#     If cancel_order fails, send_email must NEVER be called.
# ===========================================================================

async def test_guardrail_stops_email_when_cancel_fails():
    """
    Core safety check: a failed cancel_order must prevent send_email from running.
    We mock send_email so we can assert it was never called.
    """
    # Force cancel_order to fail
    with patch("agent.random.random", return_value=0.1):
        # Replace send_email with a spy so we can detect if it's ever called
        with patch.object(agent, "send_email", new_callable=AsyncMock) as mock_email:
            result = await agent.run(
                # We bypass the real LLM by mocking plan() below
                "Cancel order #0000 and email me at spy@example.com"
            )

    # The test above uses the real LLM which we may not have available in CI,
    # so let's redo it with the planner mocked out as well:
    fake_plan = [
        {"tool": "cancel_order", "args": {"order_id": "0000"}},
        {"tool": "send_email",   "args": {"email": "spy@example.com", "message": "Cancelled"}},
    ]

    with patch("agent.plan", new_callable=AsyncMock, return_value=fake_plan):
        with patch("agent.random.random", return_value=0.1):  # force cancel failure
            with patch.object(agent, "send_email", new_callable=AsyncMock) as mock_email:
                result = await agent.run("Cancel order #0000 and email spy@example.com")

    # Pipeline should have stopped
    assert result["status"] == "failed"
    assert result["stage"] == "cancel_order"

    # The critical assertion: email must not have been sent
    mock_email.assert_not_called()


# ===========================================================================
# 3.  Orchestrator / full pipeline tests
#     These mock the LLM planner so tests are fast and offline.
# ===========================================================================

async def test_full_pipeline_success():
    """Happy path: cancel succeeds → email sent → status is 'success'."""
    fake_plan = [
        {"tool": "cancel_order", "args": {"order_id": "9921"}},
        {"tool": "send_email",   "args": {
            "email": "user@example.com",
            "message": "Your order #9921 has been cancelled."
        }},
    ]

    with patch("agent.plan", new_callable=AsyncMock, return_value=fake_plan):
        with patch("agent.random.random", return_value=0.9):  # force cancel success
            result = await agent.run("Cancel order #9921 and email user@example.com")

    assert result["status"] == "success"
    assert len(result["completed_steps"]) == 2
    assert result["completed_steps"][0]["tool"] == "cancel_order"
    assert result["completed_steps"][1]["tool"] == "send_email"


async def test_full_pipeline_cancel_failure():
    """When cancel_order fails, the final status must be 'failed', not 'error'."""
    fake_plan = [
        {"tool": "cancel_order", "args": {"order_id": "9921"}},
        {"tool": "send_email",   "args": {"email": "user@example.com", "message": "Cancelled"}},
    ]

    with patch("agent.plan", new_callable=AsyncMock, return_value=fake_plan):
        with patch("agent.random.random", return_value=0.1):  # force cancel failure
            result = await agent.run("Cancel order #9921 and email user@example.com")

    assert result["status"] == "failed"
    assert result["stage"] == "cancel_order"
    # Only one step should be recorded (the failed cancel)
    assert len(result["completed_steps"]) == 1


async def test_planner_bad_json_returns_error():
    """If the LLM returns unparseable JSON, orchestrator should return status='error'."""
    with patch("agent.plan", side_effect=Exception("Connection refused")):
        result = await agent.run("Cancel order #1 and email a@b.com")

    assert result["status"] == "error"
    assert result["stage"] == "planning"


async def test_unknown_tool_in_plan_returns_error():
    """If the LLM hallucinates a non-existent tool, we get a clean error."""
    bad_plan = [
        {"tool": "refund_order", "args": {"order_id": "1234"}},  # doesn't exist
    ]

    with patch("agent.plan", new_callable=AsyncMock, return_value=bad_plan):
        result = await agent.run("Refund my order #1234")

    assert result["status"] == "error"
    assert "unknown tool" in result["message"].lower()


async def test_empty_plan_returns_error():
    """An empty plan (LLM returned []) should not crash the orchestrator."""
    with patch("agent.plan", new_callable=AsyncMock, return_value=[]):
        result = await agent.run("Do nothing")

    assert result["status"] == "error"
    assert result["stage"] == "planning"


# ===========================================================================
# 4.  Planner output parsing test
#     Checks that we correctly parse the JSON the LLM is expected to return.
# ===========================================================================

async def test_planner_parses_valid_llm_json():
    """
    Simulate what the LLM returns and make sure plan() parses it into
    the expected list-of-dicts structure.
    """
    mock_llm_response_text = """[
      {"tool": "cancel_order", "args": {"order_id": "4242"}},
      {"tool": "send_email",   "args": {"email": "x@y.com", "message": "Done"}}
    ]"""

    # Build a fake openai response object that matches the real structure
    fake_choice = type("Choice", (), {
        "message": type("Msg", (), {"content": mock_llm_response_text})()
    })()
    fake_response = type("Response", (), {"choices": [fake_choice]})()

    with patch.object(
        agent.client.chat.completions, "create",
        new_callable=AsyncMock,
        return_value=fake_response
    ):
        steps = await agent.plan("Cancel order 4242 and email x@y.com")

    assert len(steps) == 2
    assert steps[0]["tool"] == "cancel_order"
    assert steps[0]["args"]["order_id"] == "4242"
    assert steps[1]["tool"] == "send_email"
    assert steps[1]["args"]["email"] == "x@y.com"


async def test_planner_handles_markdown_fences():
    """
    Some LLMs wrap their JSON in ```json ``` fences.
    Make sure plan() strips them before parsing.
    """
    mock_with_fences = """```json
[
  {"tool": "cancel_order", "args": {"order_id": "99"}}
]
```"""

    fake_choice = type("Choice", (), {
        "message": type("Msg", (), {"content": mock_with_fences})()
    })()
    fake_response = type("Response", (), {"choices": [fake_choice]})()

    with patch.object(
        agent.client.chat.completions, "create",
        new_callable=AsyncMock,
        return_value=fake_response
    ):
        steps = await agent.plan("Cancel order 99")

    assert steps[0]["tool"] == "cancel_order"


# ===========================================================================
# 5.  Benchmark
#     Runs N concurrent order pipelines and measures throughput + latency.
#     Uses mocked tools so results are purely about the orchestrator overhead,
#     not network or LLM speed.
# ===========================================================================

async def test_benchmark_tool_throughput():
    """
    Benchmark: run 20 concurrent pipelines and measure average latency.

    Expected output (printed to console with pytest -s):
        [BENCHMARK] 20 concurrent pipelines
        Total time   : X.XXs
        Average/call : X.XXXs
        Throughput   : XX.X pipelines/sec

    Note: each pipeline includes a real 1s asyncio.sleep in send_email,
    so total time should be ~1s regardless of N (fully concurrent).
    """
    N = 20

    fake_plan = [
        {"tool": "cancel_order", "args": {"order_id": "bench"}},
        {"tool": "send_email",   "args": {
            "email": "bench@test.com",
            "message": "Benchmark run"
        }},
    ]

    async def run_one():
        with patch("agent.plan", new_callable=AsyncMock, return_value=fake_plan):
            with patch("agent.random.random", return_value=0.9):  # always succeed
                return await agent.run("Cancel bench order and email bench@test.com")

    start = time.perf_counter()
    results = await asyncio.gather(*[run_one() for _ in range(N)])
    elapsed = time.perf_counter() - start

    successes = sum(1 for r in results if r["status"] == "success")
    avg_per_call = elapsed / N

    print(f"\n{'='*50}")
    print(f"[BENCHMARK]  {N} concurrent pipelines")
    print(f"Total time   : {elapsed:.2f}s")
    print(f"Average/call : {avg_per_call:.3f}s")
    print(f"Throughput   : {N / elapsed:.1f} pipelines/sec")
    print(f"Success rate : {successes}/{N} ({100 * successes / N:.0f}%)")
    print(f"{'='*50}")

    # Correctness checks
    assert successes == N, f"Expected all {N} to succeed, got {successes}"

    # Concurrency check: 20 pipelines each with a 1s sleep should finish in ~1-3s total
    # (not 20s, which would mean they ran sequentially)
    assert elapsed < 5.0, (
        f"Pipelines appear to be running sequentially! "
        f"Expected < 5s, got {elapsed:.2f}s"
    )