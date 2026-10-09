"""Safe orchestration for the fraud investigation pipeline."""

from typing import Any

from backend.agents.detection import detect
from backend.agents.investigation import draft
from backend.agents.retrieval import retrieve
from backend.agents.verification import verify
from backend.utils.privacy import mask_pii


def run_pipeline(transaction: dict[str, Any]) -> dict[str, Any]:
    """Run the pipeline without sending labels or raw account IDs to an LLM."""
    detection = detect(transaction)
    masked_transaction = mask_pii(transaction)
    llm_transaction = {
        key: value
        for key, value in masked_transaction.items()
        if key not in {"isFraud", "isFlaggedFraud"}
    }

    if not detection["suspicious"]:
        return {
            "detection": detection,
            "transaction": llm_transaction,
            "provisions": [],
            "report": None,
            "claims": [],
        }

    provisions = retrieve(str(detection["fraud_category"]))
    report = draft(llm_transaction, provisions)
    claims = verify(report, llm_transaction, provisions)
    return {
        "detection": detection,
        "transaction": llm_transaction,
        "provisions": provisions,
        "report": report,
        "claims": claims,
    }
