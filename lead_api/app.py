"""
FastAPI service around lead_scoring.score_lead.

Run:
    pip install -r requirements.txt
    export PERPLEXITY_API_KEY=...   # Perplexity key
    export API_TOKEN=...            # callers must send  X-API-Key: <token>
    uvicorn app:app --port 8000
"""
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

import lead_scoring

MAX_BATCH = 50

app = FastAPI(title="Lead Scoring API", version="1.0.0")


class Lead(BaseModel):
    name: str = Field(..., min_length=1, examples=["Harshal"])
    email: str = Field(..., min_length=3, examples=["harshal.jain@kapiva.in"])
    website: Optional[str] = Field("", examples=["kapiva.in"])


class ScoreResult(BaseModel):
    name: str
    email: str
    domain_used: Optional[str]
    domain_source: str
    category: str  # Hot | Warm | Cold | API_ERROR
    total_score: float
    breakdown: dict
    cost_usd: float
    errors: List[str]
    company: Optional[dict]
    person: Optional[dict]


class BatchRequest(BaseModel):
    leads: List[Lead] = Field(..., min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    results: List[ScoreResult]
    total_cost_usd: float


def require_token(x_api_key: Optional[str] = Header(None)):
    expected = os.environ.get("API_TOKEN")
    if not expected:
        raise HTTPException(503, "API_TOKEN is not configured on the server")
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(401, "Invalid or missing X-API-Key")


def require_perplexity_key():
    if not os.environ.get("PERPLEXITY_API_KEY"):
        raise HTTPException(503, "PERPLEXITY_API_KEY is not configured")


def _score(lead: Lead) -> dict:
    return lead_scoring.score_lead(lead.name, lead.email, lead.website or "")


@app.get("/health")
def health():
    return {"status": "ok",
            "perplexity_key_configured": bool(os.environ.get("PERPLEXITY_API_KEY"))}


@app.post("/score", response_model=ScoreResult,
          dependencies=[Depends(require_token), Depends(require_perplexity_key)])
async def score(lead: Lead):
    return await run_in_threadpool(_score, lead)


@app.post("/score/batch", response_model=BatchResponse,
          dependencies=[Depends(require_token), Depends(require_perplexity_key)])
async def score_batch(req: BatchRequest):
    def run():
        with ThreadPoolExecutor(max_workers=4) as ex:
            return list(ex.map(_score, req.leads))

    results = await run_in_threadpool(run)
    return {"results": results,
            "total_cost_usd": round(sum(r["cost_usd"] for r in results), 6)}
