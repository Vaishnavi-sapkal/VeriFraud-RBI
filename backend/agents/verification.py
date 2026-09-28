"""
Module 4 — Verification Agent (Gemini version)
backend/agents/verification.py

Takes the case report (Module 3 output), the original flagged transaction
(Module 1 output), and the retrieved RBI provisions (Module 2 output), and
asks Gemini to extract every material claim in the report and verify each
one against the correct source of truth.
"""

import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-3.8-flash"

# Forces Gemini's output into this exact shape — same approach as investigation.py
CLAIMS_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "claim_text": {"type": "STRING"},
            "claim_type": {
                "type": "STRING",
                "enum": ["amount", "relationship", "citation"],
            },
            "verification_status": {
                "type": "STRING",
                "enum": ["Supported", "Unsupported", "Uncertain"],
            },
            "failure_type": {
                "type": "STRING",
                "enum": [
                    "Contradicted by Evidence",
                    "Evidence Not Found",
                    "Near-Miss/Conflated",
                    "Citation Misapplied",
                    "None",
                ],
            },
        },
        "required": ["claim_text", "claim_type", "verification_status", "failure_type"],
    },
}


def _format_report(report: dict) -> str:
    """Turn draft()'s structured report dict into readable text for the prompt."""
    if "error" in report:
        # draft() failed to parse — nothing meaningful to verify
        return f"[UNPARSEABLE REPORT]\n{report.get('raw_response', '')}"

    evidence_lines = "\n".join(f"  - {e}" for e in report.get("evidence", []))

    return f"""Summary: {report.get('summary', '')}
Pattern: {report.get('pattern', '')}
Evidence:
{evidence_lines}
Classification: {report.get('classification', '')}
Reasoning: {report.get('reasoning', '')}
Regulatory Reference: {report.get('regulatory_reference', '')}"""


def _build_verification_prompt(report_text: str, transaction: dict, provisions: list[dict]) -> str:
    txn_lines = "\n".join(f"- {k}: {v}" for k, v in transaction.items())

    provisions_lines = "\n\n".join(
        f"[{i + 1}] {p['citation']}\n{p['text']}"
        for i, p in enumerate(provisions)
    )

    prompt = f"""You are a verification agent reviewing a financial crime case report for factual accuracy.

CASE REPORT:
{report_text}

ORIGINAL TRANSACTION DATA (ground truth for amounts/relationships):
{txn_lines}

RETRIEVED RBI PROVISIONS (ground truth for regulatory citations):
{provisions_lines}

TASK:
1. Identify every material claim in the case report - specifically:
   - Amount claims (any dollar/rupee figure, percentage, or count)
   - Relationship claims (account holder identity, linked accounts, beneficiary relationships, employer, etc.)
   - Citation claims (any reference to a regulation, RBI circular, master direction, or section number)
2. For each claim, compare it against the correct source of truth:
   - Amount/relationship claims -> check against ORIGINAL TRANSACTION DATA only
   - Citation claims -> check against RETRIEVED RBI PROVISIONS only
3. Label each claim's verification_status as one of: "Supported", "Unsupported", "Uncertain"
4. If verification_status is "Unsupported", assign exactly one failure_type from:
   "Contradicted by Evidence", "Evidence Not Found", "Near-Miss/Conflated", "Citation Misapplied"
   If Supported or Uncertain, set failure_type to "None".
"""
    return prompt


def verify(report: dict, transaction: dict, provisions: list[dict]) -> list[dict]:
    """
    Verify every material claim in a case report against the transaction data
    and retrieved RBI provisions.

    Args:
        report: dict as returned by draft() (summary, pattern, evidence,
                classification, reasoning, regulatory_reference)
        transaction: dict of transaction fields, same one passed to draft()
        provisions: list of dicts with 'citation' and 'text' keys, as returned by retrieve()

    Returns:
        list of claim dicts: claim_text, claim_type, verification_status, failure_type.
        On parse failure, returns an empty list rather than crashing the caller.
    """
    report_text = _format_report(report)
    prompt = _build_verification_prompt(report_text, transaction, provisions)

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CLAIMS_SCHEMA,
            temperature=0,
        ),
    )

    raw_text = response.text.strip()

    try:
        claims = json.loads(raw_text)
        if not isinstance(claims, list):
            raise ValueError("Expected a JSON array of claims")
    except (json.JSONDecodeError, ValueError) as e:
        print(f"[verify()] Failed to parse claims JSON: {e}")
        print(f"[verify()] Raw response was: {raw_text}")
        return []

    # Normalize "None" string back to actual null, matching your CLAIM table convention
    for c in claims:
        if c.get("failure_type") == "None":
            c["failure_type"] = None

    return claims


if __name__ == "__main__":
    fake_report = {
        "summary": "A transfer of Rs.12,500 was made from account ACC001 to ACC002.",
        "pattern": "Mule-account pass-through",
        "evidence": ["Amount exceeds Rs.10,000 reporting threshold", "Receiver account opened recently"],
        "classification": "Money Mule Activity",
        "reasoning": "The transaction size and account age match known mule patterns, violating RBI KYC guidelines Section 5.",
        "regulatory_reference": "RBI KYC Master Direction, Section 5",
    }
    fake_transaction = {"amount": 12500.00, "sender_account": "ACC001", "receiver_account": "ACC002"}
    fake_provisions = [{"citation": "RBI KYC Master Direction, Section 5", "text": "Financial institutions must verify beneficiary identity for transfers exceeding Rs.10,000."}]

    result = verify(fake_report, fake_transaction, fake_provisions)
    print(json.dumps(result, indent=2))