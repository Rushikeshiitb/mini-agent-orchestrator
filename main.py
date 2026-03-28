from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import agent

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Mini Agent Orchestrator",
    description=(
        "A lightweight, event-driven order processing agent. "
        "Send a natural language request and the agent plans + executes the steps."
    ),
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class ProcessRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=5,
        example="Cancel my order #9921 and email me the confirmation at user@example.com.",
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def health_check():
    """Simple health-check endpoint so you can verify the server is running."""
    return {"status": "ok", "message": "Mini Agent Orchestrator is running."}


@app.post("/process")
async def process_request(body: ProcessRequest):
    """
    Receives a natural language instruction, generates a plan with Llama 3.2,
    and executes it asynchronously.

    Returns the outcome of each step, plus a top-level status field:
      - "success"  → everything worked
      - "failed"   → a tool (e.g. cancel_order) returned an error; pipeline halted
      - "error"    → something unexpected happened (bad LLM output, unknown tool, etc.)
    """
    if not body.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    result = await agent.run(body.message)
    return result