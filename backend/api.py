"""FastAPI surface for the VeriFraud dashboard."""

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.agents.detection import detect
from backend.utils.privacy import mask_pii

DATA_DIR = Path(__file__).resolve().parent / "data"
EXPERIMENT_DIR = Path(__file__).resolve().parent / "experiments"
RAW_ACCOUNT = re.compile(r"\b[CM]\d+\b")

# Load the project-local secret before /health or /analyze read it. The key is
# never returned by this API or sent to the browser.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

app = FastAPI(title="VeriFraud API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LabRequest(BaseModel):
    transaction_id: int
    injection: Literal["wrong_amount", "fake_relationship", "bad_citation"]


@lru_cache(maxsize=1)
def _transactions() -> list[dict[str, Any]]:
    return pd.read_csv(DATA_DIR / "flagged_transactions.csv").to_dict("records")


@lru_cache(maxsize=1)
def _experiment() -> dict[str, Any]:
    return json.loads((EXPERIMENT_DIR / "results.json").read_text(encoding="utf-8"))


def _redact(value: Any, raw_accounts: set[str] | None = None) -> Any:
    """Defence in depth: no route can emit CSV account identifiers."""
    raw_accounts = raw_accounts or set()
    if isinstance(value, dict):
        return {key: _redact(item, raw_accounts) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item, raw_accounts) for item in value]
    if isinstance(value, str):
        for account in raw_accounts:
            value = value.replace(account, "[REDACTED_ACCOUNT]")
        return RAW_ACCOUNT.sub("[REDACTED_ACCOUNT]", value)
    return value


def _safe_transaction(index: int, transaction: dict[str, Any]) -> dict[str, Any]:
    masked = mask_pii(transaction)
    masked.pop("isFraud", None)
    masked.pop("isFlaggedFraud", None)
    return {"id": index, **masked, "detection": detect(transaction)}


def _get_transaction(transaction_id: int) -> dict[str, Any]:
    transactions = _transactions()
    if transaction_id < 0 or transaction_id >= len(transactions):
        raise HTTPException(status_code=404, detail="Transaction not found")
    return transactions[transaction_id]


@app.get("/api/health")
def health() -> dict[str, Any]:
    chroma_ready = (DATA_DIR / "chroma").is_dir()
    return {
        "status": "ok",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "chroma_ready": chroma_ready,
    }


@app.get("/api/transactions")
def transactions(
    page: int = Query(1, ge=1), size: int = Query(20, ge=1, le=100)
) -> dict[str, Any]:
    rows = _transactions()
    start = (page - 1) * size
    return {
        "items": [_safe_transaction(i, row) for i, row in enumerate(rows[start:start + size], start)],
        "page": page,
        "size": size,
        "total": len(rows),
    }


@lru_cache(maxsize=128)
def _analyze_cached(transaction_id: int) -> dict[str, Any]:
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not configured on the server")
    transaction = _get_transaction(transaction_id)
    # Keep Gemini-dependent modules out of API startup so health and precomputed
    # artifacts remain available when the key/dependencies are unavailable.
    from backend.pipeline import run_pipeline
    result = run_pipeline(transaction)
    return _redact(result, {str(transaction.get("nameOrig", "")), str(transaction.get("nameDest", ""))})


@app.post("/api/analyze/{transaction_id}")
def analyze(transaction_id: int) -> dict[str, Any]:
    try:
        return {"id": transaction_id, **_analyze_cached(transaction_id)}
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Chroma index not built: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Analysis failed: {exc}") from exc


@app.post("/api/lab/inject")
def inject_lab(request: LabRequest) -> dict[str, Any]:
    """Return an injection comparison from the stored experiment when available."""
    from backend.experiments.error_injection import (
        inject_bad_citation,
        inject_fake_relationship,
    )

    for result in _experiment().get("per_transaction", []):
        if result.get("transaction_index") == request.transaction_id:
            corrupt_key = {
                "wrong_amount": "corrupted_amount_report",
                "fake_relationship": "original_report",
                "bad_citation": "original_report",
            }[request.injection]
            report = result["original_report"]
            if request.injection == "wrong_amount":
                corrupted = result.get(corrupt_key)
                claims = result.get("amount_claims", [])
            elif request.injection == "fake_relationship":
                corrupted = inject_fake_relationship(report, "ACC_SOURCE", "ACC_DESTINATION")
                claims = [result.get("fake_relationship", {})]
            else:
                corrupted = inject_bad_citation(report, [])
                claims = [result.get("bad_citation", {})]
            return {"transaction_id": request.transaction_id, "injection": request.injection,
                    "clean_report": report, "corrupted_report": corrupted,
                    "verifier_result": claims}
    raise HTTPException(status_code=404, detail="No precomputed experiment case for this transaction")


@app.get("/api/experiment/results")
def experiment_results() -> dict[str, Any]:
    return _experiment()


@app.get("/api/reports")
def reports() -> list[dict[str, Any]]:
    reports_data = json.loads((DATA_DIR / "investigation_reports.json").read_text(encoding="utf-8"))
    return [_redact(report) for report in reports_data]
