import asyncio
import json
import random
import re
import logging
from openai import AsyncOpenAI

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# Ollama exposes an OpenAI-compatible REST API on localhost:11434
# We just point the official openai client at it instead of api.openai.com
client = AsyncOpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",          # Ollama doesn't check the key, but the client requires one
)

MODEL = "llama3.2"             # must match the name you pulled with: ollama pull llama3.2


# ---------------------------------------------------------------------------
# Tools  (the async "actions" the agent can take)
# ---------------------------------------------------------------------------

async def cancel_order(order_id: str) -> dict:
    """
    Simulates cancelling an order.
    20% of the time it randomly fails to mimic real-world unreliability.
    """
    log.info(f"[tool] cancel_order called  →  order_id={order_id}")
    await asyncio.sleep(0.5)   # pretend we hit an orders DB

    if random.random() < 0.2:
        log.warning(f"[tool] cancel_order FAILED for order {order_id}")
        return {
            "success": False,
            "order_id": order_id,
            "error": (
                f"Could not cancel order #{order_id}. "
                "It may have already shipped or the ID doesn't exist."
            ),
        }

    log.info(f"[tool] cancel_order SUCCESS for order {order_id}")
    return {
        "success": True,
        "order_id": order_id,
        "message": f"Order #{order_id} has been successfully cancelled.",
    }


async def send_email(email: str, message: str) -> dict:
    """
    Simulates sending an email.  Always succeeds; takes ~1 second (async sleep).
    """
    log.info(f"[tool] send_email called  →  to={email}")
    await asyncio.sleep(1)     # simulate SMTP round-trip

    log.info(f"[tool] send_email SUCCESS  →  to={email}")
    return {
        "success": True,
        "email": email,
        "message": f"Confirmation email sent to {email}.",
    }


# Map tool names (as the LLM will write them) to the actual functions above
TOOLS = {
    "cancel_order": cancel_order,
    "send_email": send_email,
}


# ---------------------------------------------------------------------------
# Planner  (asks the LLM to turn free-form text into structured steps)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an order-management assistant that converts user requests
into a precise sequence of tool calls.

Available tools:
  - cancel_order(order_id: str)
      Cancels an order.  order_id is the numeric/alphanumeric ID (e.g. "9921").
  - send_email(email: str, message: str)
      Sends an email to the user.

Rules:
1. Respond ONLY with a valid JSON array — no explanation, no markdown fences.
2. Each element must be an object with exactly two keys:
     "tool"  : name of the tool (string)
     "args"  : dictionary of keyword arguments for that tool
3. Write a clear, human-readable confirmation message for send_email.
4. The array must be ordered: cancellation first, then email.

Example output for "Cancel order #9921 and email user@example.com":
[
  {"tool": "cancel_order", "args": {"order_id": "9921"}},
  {"tool": "send_email",   "args": {"email": "user@example.com",
                                    "message": "Your order #9921 has been successfully cancelled."}}
]"""


async def plan(user_request: str) -> list[dict]:
    """
    Sends the user's natural language request to Llama 3.2 and gets back
    an ordered list of tool-call steps.

    Raises json.JSONDecodeError if the model returns something unparseable
    (which the orchestrator will catch and turn into a clean error response).
    """
    log.info(f"[planner] Generating plan for: {user_request!r}")

    response = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_request},
        ],
        temperature=0,       # keep it deterministic for tool-call parsing
    )

    raw = response.choices[0].message.content.strip()
    log.info(f"[planner] Raw LLM output: {raw}")

    # Strip markdown code fences in case the model wraps its JSON
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

    steps = json.loads(raw)
    log.info(f"[planner] Parsed {len(steps)} step(s): {steps}")
    return steps


# ---------------------------------------------------------------------------
# Orchestrator  (runs the plan; enforces the cancel-before-email guardrail)
# ---------------------------------------------------------------------------

async def run(user_request: str) -> dict:
    """
    Main entry point called by the API layer.

    1. Asks the planner for a list of steps.
    2. Executes each step in order.
    3. Stops immediately if any step fails, returning a clear error payload.
    4. Returns a structured result the API layer can send straight to the client.
    """

    # --- Phase 1: Plan -------------------------------------------------
    try:
        steps = await plan(user_request)
    except json.JSONDecodeError as e:
        log.error(f"[orchestrator] Planning failed — bad JSON from LLM: {e}")
        return {
            "status": "error",
            "stage": "planning",
            "message": "The AI planner returned an unreadable response. Please try again.",
        }
    except Exception as e:
        log.error(f"[orchestrator] Planning failed: {e}")
        return {
            "status": "error",
            "stage": "planning",
            "message": f"Could not reach the AI planner: {str(e)}",
        }

    if not steps:
        return {
            "status": "error",
            "stage": "planning",
            "message": "The planner produced an empty plan — nothing to do.",
        }

    # --- Phase 2: Execute ----------------------------------------------
    completed = []

    for step in steps:
        tool_name = step.get("tool", "").strip()
        args      = step.get("args", {})

        if tool_name not in TOOLS:
            log.error(f"[orchestrator] Unknown tool: {tool_name!r}")
            return {
                "status": "error",
                "stage": "execution",
                "message": f"Unknown tool requested by planner: '{tool_name}'",
                "completed_steps": completed,
            }

        log.info(f"[orchestrator] Executing step: {tool_name}({args})")

        try:
            result = await TOOLS[tool_name](**args)
        except TypeError as e:
            # Wrong arguments passed by the planner
            log.error(f"[orchestrator] Bad arguments for {tool_name}: {e}")
            return {
                "status": "error",
                "stage": "execution",
                "message": f"The planner provided invalid arguments for '{tool_name}': {e}",
                "completed_steps": completed,
            }

        completed.append({"tool": tool_name, "args": args, "result": result})

        # Guardrail: a failed step stops the whole pipeline
        if not result.get("success"):
            log.warning(f"[orchestrator] Step '{tool_name}' failed — halting pipeline.")
            return {
                "status": "failed",
                "stage": tool_name,
                "message": result.get("error", f"Step '{tool_name}' failed for an unknown reason."),
                "completed_steps": completed,
            }

    # --- Phase 3: Done -------------------------------------------------
    log.info("[orchestrator] All steps completed successfully.")
    return {
        "status": "success",
        "message": "All steps completed successfully.",
        "completed_steps": completed,
    }