import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-3.5-flash-lite"

REPORT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "summary": {"type": "STRING"},
        "pattern": {"type": "STRING"},
        "evidence": {"type": "ARRAY", "items": {"type": "STRING"}},
        "classification": {"type": "STRING"},
        "reasoning": {"type": "STRING"},
        "regulatory_reference": {"type": "STRING"},
    },
    "required": [
        "summary",
        "pattern",
        "evidence",
        "classification",
        "reasoning",
        "regulatory_reference",
    ],
}


def _build_prompt(transaction: dict, provisions: list[dict]) -> str:

    txn_lines = "\n".join(f"- {k}: {v}" for k, v in transaction.items())

    provisions_lines = "\n\n".join(
        f"[{i + 1}] {p['citation']}\n{p['text']}"
        for i, p in enumerate(provisions)
    )

    prompt = f"""You are a fraud investigation analyst at an Indian bank, preparing a case report for a transaction that has been automatically flagged as suspicious.

TRANSACTION DETAILS:
{txn_lines}

RELEVANT RBI PROVISIONS (retrieved from the RBI Master Directions on Fraud Risk Management):
{provisions_lines}

TASK:
Analyze the transaction against the retrieved RBI provisions above and produce a case report with these fields:
- summary: a 2-3 sentence plain-language summary of what happened in this transaction
- pattern: the specific fraud pattern or typology this transaction matches (e.g. account draining, structuring, mule-account pass-through)
- evidence: a list of concrete data points from the transaction that support this classification
- classification: one short label for the type of fraud (e.g. "Account Takeover", "Money Mule Activity")
- reasoning: a short paragraph explaining how the evidence and the RBI provisions above led to this classification
- regulatory_reference: the specific RBI provision citation(s) from above that are most relevant to this case
"""
    return prompt


def draft(transaction: dict, provisions: list[dict]) -> dict:
    prompt = _build_prompt(transaction, provisions)

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=REPORT_SCHEMA,
        ),
    )

    raw_text = response.text.strip()

    try:
        report = json.loads(raw_text)
    except json.JSONDecodeError:
        # response_schema makes this rare, but keep the safety net just in case.
        cleaned = raw_text.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

        start = cleaned.find("{")
        end = cleaned.rfind("}")

        report = None
        if start != -1 and end != -1:
            try:
                report = json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                report = None

        if report is None:
            report = {
                "error": "Failed to parse JSON from model response",
                "raw_response": raw_text,
            }

    return report