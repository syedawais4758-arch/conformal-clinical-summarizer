from typing import Literal

from pydantic import BaseModel, Field


class VerifyRequest(BaseModel):
    source: str = Field(..., min_length=1, description="Source clinical note(s)")
    summary: str = Field(..., description="Summary to audit")
    check_omissions: bool = True


class SummarizeRequest(BaseModel):
    source: str = Field(..., min_length=1)
    max_new_tokens: int = Field(220, ge=32, le=1024)


class CalibrateRequest(BaseModel):
    alpha: float = Field(0.05, gt=0, lt=1)
    delta: float = Field(0.1, gt=0, lt=1)
    method: Literal["crc", "ltt"] = "crc"
    group_conditional: bool = True
    n_summaries: int = Field(400, ge=50, le=5000)


class ClaimOut(BaseModel):
    claim: str
    category: str
    entailment: float
    contradiction: float
    score: float
    threshold: float
    kept: bool
    best_window: str


class VerifyResponse(BaseModel):
    guarantee: str | None
    claims: list[ClaimOut]
    safe_summary: str
    n_claims: int
    n_flagged: int
    omissions: list[str] | None = None
    drift: dict | None = None


class SummarizeResponse(VerifyResponse):
    raw_summary: str
