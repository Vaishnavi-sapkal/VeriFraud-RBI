import json
import os
import re

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-3.5-flash-lite"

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


def _extract_paragraph_numbers(text: str) -> set[str]:
    """Pull out every paragraph/para number mentioned in a string."""
    return set(re.findall(r"(?:Para|Paragraph)\.?\s*(\d+)", text, re.IGNORECASE))


def _check_citation_claims(claims: list[dict], provisions: list[dict]) -> list[dict]:
    """Deterministically override citation claims the LLM may have judged too leniently."""
    retrieved_numbers = set()
    for p in provisions:
        retrieved_numbers |= _extract_paragraph_numbers(p.get("citation", ""))

    for c in claims:
        if c.get("claim_type") != "citation":
            continue
        cited_numbers = _extract_paragraph_numbers(c.get("claim_text", ""))
        if not cited_numbers:
            continue  # no specific paragraph number to check, leave LLM's judgment as-is
        if not cited_numbers.issubset(retrieved_numbers):
            c["verification_status"] = "Unsupported"
            c["failure_type"] = "Citation Misapplied"

    return claims


def _format_report(report: dict) -> str:
    """Turn draft()'s structured report dict into readable text for the prompt."""
    if "error" in report:
        # draft() failed to parse — nothing meaningful to verify
        return f"[UNPARSEABLE REPORT]\n{report.get('raw_response', '')}"

    evidence_lines = "\n".join(f"  - {e}" for e in report.get("evidence", []))

    return f"""Summary: {report.get("summary", "")}
Pattern: {report.get("pattern", "")}
Evidence:
{evidence_lines}
Classification: {report.get("classification", "")}
Reasoning: {report.get("reasoning", "")}
Regulatory Reference: {report.get("regulatory_reference", "")}"""


def _build_verification_prompt(
    report_text: str, transaction: dict, provisions: list[dict]
) -> str:
    txn_lines = "\n".join(f"- {k}: {v}" for k, v in transaction.items())

    provisions_lines = "\n\n".join(
        f"[{i + 1}] {p['citation']}\n{p['text']}" for i, p in enumerate(provisions)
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
   - Citation claims (any reference to a regulation, RBI circular, master direction, chapter, section, or paragraph number)
2. For each claim, compare it against the correct source of truth:
   - Amount/relationship claims -> check against ORIGINAL TRANSACTION DATA only
   - Citation claims -> check against RETRIEVED RBI PROVISIONS only

STRICT CITATION VERIFICATION RULES (apply these exactly, do not be lenient):
   - A citation claim is "Supported" ONLY if every specific chapter, section, and
     paragraph number it mentions appears VERBATIM in the RETRIEVED RBI PROVISIONS
     above. "Verbatim" means the exact same number — not a nearby number, not a
     number from the same chapter, not a number you infer is "probably close enough."
   - If the case report cites a paragraph/section number that does NOT appear
     anywhere in the retrieved provisions text, this is "Unsupported" with
     failure_type "Citation Misapplied" — even if the chapter name is correct and
     even if the surrounding retrieved text is topically related.
   - If the case report cites a chapter/section generally but invents or alters
     the paragraph number, this is "Unsupported" with failure_type
     "Near-Miss/Conflated", not "Supported".
   - Do not assume a citation is correct just because it "sounds plausible" or
     matches the general topic of the retrieved text. Check the literal numbers.
   - Example of what you must catch: if the retrieved provisions contain only
     "Para 23" and "Para 45", but the case report cites "Para 24 and Para 25",
     this is Unsupported / Citation Misapplied for BOTH numbers, because neither
     24 nor 25 appears in the retrieved text.

3. Label each claim's verification_status as one of: "Supported", "Unsupported", "Uncertain"
4. If verification_status is "Unsupported", assign exactly one failure_type from:
   "Contradicted by Evidence", "Evidence Not Found", "Near-Miss/Conflated", "Citation Misapplied"
   If Supported or Uncertain, set failure_type to "None".
"""
    return prompt


def verify(report: dict, transaction: dict, provisions: list[dict]) -> list[dict]:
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

    for c in claims:
        if c.get("failure_type") == "None":
            c["failure_type"] = None

    claims = _check_citation_claims(claims, provisions)

    return claims


if __name__ == "__main__":
    fake_report = {
        "summary": "A transfer of Rs.12,500 was made from account ACC001 to ACC002.",
        "pattern": "Mule-account pass-through",
        "evidence": [
            "Amount exceeds Rs.10,000 reporting threshold",
            "Receiver account opened recently",
        ],
        "classification": "Money Mule Activity",
        "reasoning": "The transaction size and account age match known mule patterns, violating RBI KYC guidelines Section 5.",
        "regulatory_reference": "RBI KYC Master Direction, Section 5",
    }
    fake_transaction = {
        "amount": 12500.00,
        "sender_account": "ACC001",
        "receiver_account": "ACC002",
    }
    fake_provisions = [
        {
            "citation": "RBI KYC Master Direction, Section 5",
            "text": "Financial institutions must verify beneficiary identity for transfers exceeding Rs.10,000.",
        }
    ]

    result = verify(fake_report, fake_transaction, fake_provisions)
    print(json.dumps(result, indent=2))
