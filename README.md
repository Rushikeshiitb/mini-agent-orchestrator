# Mini Agent Orchestrator

A lightweight, event-driven **order processing agent** built with Python, FastAPI, and **Llama 3.2** (running locally via Ollama). It accepts natural language requests, uses an LLM to plan a sequence of tool calls, and executes them asynchronously — with proper guardrails and error handling.

> **No LangChain. No OpenAI API key. Just raw Python and a local LLM.**

---

## What This Does

You send a plain English request like:

```
"Cancel my order #9921 and email me the confirmation at user@example.com."
```

The agent:
1. **Plans** — sends the request to Llama 3.2 and gets back a structured list of steps (e.g., `cancel_order`, then `send_email`)
2. **Executes** — runs each step asynchronously using mock tool functions
3. **Guards** — if `cancel_order` fails (simulated 20% failure rate), it immediately halts the pipeline and does **not** send the email
4. **Responds** — returns a clear JSON result showing what succeeded, what failed, and why

---

## Project Structure

```
mini-agent-orchestrator/
│
├── main.py              # FastAPI app — the single POST /process endpoint
├── agent.py             # Core logic: tools, planner (LLM call), orchestrator
├── test_agent.py        # Unit + integration tests and a benchmark
├── requirements.txt     # Python dependencies
└── README.md            # You are here
```

### File Responsibilities

| File | What it does |
|---|---|
| `main.py` | Thin API layer. Defines the `/process` endpoint and request/response schema. Calls `agent.run()`. |
| `agent.py` | Everything meaty. Contains the two async tools (`cancel_order`, `send_email`), the LLM planner (`plan()`), and the orchestrator (`run()`). |
| `test_agent.py` | Pytest-based tests. Covers happy path, failure guardrail, bad input, and a throughput benchmark. |

---

## Architecture

```
POST /process  {"message": "..."}
       │
       ▼
  orchestrator.run(user_request)
       │
       ├──► planner.plan(user_request)
       │         │
       │         └──► Llama 3.2 (via Ollama on localhost:11434)
       │                   returns: JSON array of steps
       │
       └──► for each step in plan:
                 │
                 ├── cancel_order(order_id)   ← async, 20% random failure
                 │       if FAIL → stop pipeline, return "failed" status
                 │       if OK  → continue
                 │
                 └── send_email(email, message) ← async, 1s simulated delay
                         returns "success" status
```

### Key Design Decisions

**1. No heavy frameworks**
The planner is a single `AsyncOpenAI` client call. Ollama exposes an OpenAI-compatible REST API on `localhost:11434`, so we just point the official `openai` Python package there. No LangChain, no LlamaIndex — just HTTP.

**2. Guardrail via sequential execution + success checks**
Every tool returns a dict with a `"success"` boolean. The orchestrator checks this after every step. If any step fails, the pipeline halts immediately. This prevents nonsensical outcomes like sending a "your order is cancelled" email when the cancellation actually failed.

**3. Fully async throughout**
FastAPI + Python's `asyncio` means the server never blocks. Both tools use `await asyncio.sleep(...)` to simulate I/O. The LLM call is also async (`AsyncOpenAI`). Under load, the server can handle multiple concurrent requests without threads.

**4. Stateless by design**
Each request carries all the context it needs. There's no database or session store. This keeps the code simple and easy to reason about — each call to `agent.run()` is completely independent.

**5. Structured LLM output via prompt engineering**
The system prompt instructs the LLM to return *only* a JSON array with a specific shape. We use `temperature=0` for deterministic outputs. We also strip markdown code fences (` ```json ``` `) in case the model wraps its response in them, making parsing robust.

---

## Prerequisites

Make sure you have the following installed on your Windows machine before starting:

- **Python 3.10 or higher** — [python.org/downloads](https://www.python.org/downloads/)
- **Ollama** — [ollama.com/download](https://ollama.com/download) (for running Llama 3.2 locally)
- **Git** — [git-scm.com](https://git-scm.com/downloads) (to clone the repo)

---

## Installation & Setup (Windows)

### Step 1 — Install Ollama and pull the model

Download and run the Ollama installer from [ollama.com/download](https://ollama.com/download). Once installed, open **Command Prompt** or **PowerShell** and run:

```powershell
# Download the Llama 3.2 model (~2 GB, one-time download)
ollama pull llama3.2
```

Ollama runs as a background service on Windows automatically after install. You can verify it's running by visiting `http://localhost:11434` in your browser — you should see `Ollama is running`.

If it's not running, start it manually:
```powershell
ollama serve
```

### Step 2 — Clone the repository

```powershell
git clone https://github.com/YOUR_USERNAME/mini-agent-orchestrator.git
cd mini-agent-orchestrator
```

### Step 3 — Create a Python virtual environment

```powershell
python -m venv venv
```

### Step 4 — Activate the virtual environment

```powershell
venv\Scripts\activate
```

You should see `(venv)` appear at the start of your terminal prompt. You need to do this every time you open a new terminal window.

### Step 5 — Install dependencies

```powershell
pip install -r requirements.txt
```

---

## Running the Server

Make sure your virtual environment is activated (`(venv)` in the prompt), then:

```powershell
uvicorn main:app --reload
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process
```

The `--reload` flag means the server automatically restarts when you edit a file. Remove it in production.

---

## Using the API

### Option 1 — Swagger UI (easiest)

Open your browser and go to:
```
http://localhost:8000/docs
```

FastAPI auto-generates a full interactive UI. Click **POST /process → Try it out**, type your message, and hit **Execute**.

### Option 2 — curl (PowerShell)

```powershell
curl -X POST http://localhost:8000/process `
  -H "Content-Type: application/json" `
  -d '{"message": "Cancel my order #9921 and email me the confirmation at user@example.com."}'
```

### Option 3 — curl (Command Prompt)

```cmd
curl -X POST http://localhost:8000/process -H "Content-Type: application/json" -d "{\"message\": \"Cancel my order #9921 and email me the confirmation at user@example.com.\"}"
```

### Option 4 — Python requests

```python
import requests

response = requests.post(
    "http://localhost:8000/process",
    json={"message": "Cancel my order #9921 and email me the confirmation at user@example.com."}
)
print(response.json())
```

---

## Example Responses

### Success (happens ~80% of the time)

```json
{
  "status": "success",
  "message": "All steps completed successfully.",
  "completed_steps": [
    {
      "tool": "cancel_order",
      "args": {"order_id": "9921"},
      "result": {
        "success": true,
        "order_id": "9921",
        "message": "Order #9921 has been successfully cancelled."
      }
    },
    {
      "tool": "send_email",
      "args": {
        "email": "user@example.com",
        "message": "Your order #9921 has been successfully cancelled."
      },
      "result": {
        "success": true,
        "email": "user@example.com",
        "message": "Confirmation email sent to user@example.com."
      }
    }
  ]
}
```

### Failure — cancel_order fails (happens ~20% of the time)

The email is **not** sent. The pipeline stops cleanly.

```json
{
  "status": "failed",
  "stage": "cancel_order",
  "message": "Could not cancel order #9921. It may have already shipped or the ID doesn't exist.",
  "completed_steps": [
    {
      "tool": "cancel_order",
      "args": {"order_id": "9921"},
      "result": {
        "success": false,
        "order_id": "9921",
        "error": "Could not cancel order #9921. It may have already shipped or the ID doesn't exist."
      }
    }
  ]
}
```

### Health check

```
GET http://localhost:8000/
```
```json
{"status": "ok", "message": "Mini Agent Orchestrator is running."}
```

---

## Running Tests

Make sure the virtual environment is activated, then:

```powershell
# Install pytest if not already installed
pip install pytest pytest-asyncio

# Run all tests
pytest test_agent.py -v

# Run only the benchmark
pytest test_agent.py -v -k "benchmark"

# Run tests and show print output (useful for benchmark results)
pytest test_agent.py -v -s
```

### What the tests cover

| Test | What it checks |
|---|---|
| `test_cancel_order_success` | `cancel_order` returns `success: true` when it doesn't randomly fail |
| `test_cancel_order_failure` | `cancel_order` returns `success: false` when forced to fail |
| `test_send_email` | `send_email` always returns `success: true` and takes ~1 second |
| `test_guardrail_stops_email` | If `cancel_order` fails, `send_email` is never called |
| `test_full_pipeline_success` | Full happy-path run through the orchestrator with a mocked LLM |
| `test_full_pipeline_cancel_failure` | Orchestrator returns `"failed"` status when cancel fails |
| `test_planner_output_parsing` | Verifies the JSON the LLM returns is parsed correctly |
| `test_invalid_tool_in_plan` | Unknown tool name returns a clean `"error"` response |
| `test_benchmark_tool_throughput` | Runs 20 concurrent `cancel_order` + `send_email` pairs and reports average time |

---

## Dependencies

| Package | Version | Why |
|---|---|---|
| `fastapi` | 0.115.0 | Web framework — async, fast, auto-docs |
| `uvicorn` | 0.30.6 | ASGI server to run FastAPI |
| `openai` | 1.51.0 | Client library (pointed at Ollama, not OpenAI) |
| `pydantic` | 2.9.2 | Request/response validation (comes with FastAPI) |

Dev/test only:
```powershell
pip install pytest pytest-asyncio
```

---

## Troubleshooting

**`ollama: command not found` / `'ollama' is not recognized`**
Restart your terminal after installing Ollama. If still not found, add Ollama to your PATH manually or reinstall.

**`Connection refused` on port 11434**
Ollama isn't running. Start it with `ollama serve` in a separate terminal window, or check the system tray for the Ollama icon.

**`model "llama3.2" not found`**
Run `ollama pull llama3.2` to download it first.

**`(venv)` not showing in prompt**
You haven't activated the virtual environment. Run `venv\Scripts\activate` from the project folder.

**LLM returns non-JSON output**
Rare, but can happen. The orchestrator catches `json.JSONDecodeError` and returns a clean `"error"` response. Try the request again — with `temperature=0` the model is almost always consistent.

---