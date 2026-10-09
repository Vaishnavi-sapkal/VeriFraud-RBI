import copy
import json
import re
import time
from decimal import Decimal, InvalidOperation

import pandas as pd

from backend.agents.detection import detect
from backend.agents.investigation import draft
from backend.agents.retrieval import retrieve
from backend.agents.verification import verify
from backend.utils.privacy import mask_pii


def _call_with_retry(fn, *args, max_retries=5, **kwargs):
    """Call fn(*args, **kwargs), retrying on 429 rate-limit errors using
    the server's own suggested retry delay."""
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            msg = str(e)
            if "RESOURCE_EXHAUSTED" in msg or "429" in msg:
                match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)", msg)
                delay = int(match.group(1)) + 2 if match else 15
                print(
                    f"  Rate limited, waiting {delay}s before retry {attempt + 1}/{max_retries}..."
                )
                time.sleep(delay)
            else:
                raise
    raise RuntimeError(f"Failed after {max_retries} retries")


_AMOUNT_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_,.])(?P<amount>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![A-Za-z0-9_]|\.\d|,\d)"
)
_RAW_ACCOUNT_ID = re.compile(r"\b[CM]\d+\b")


def _replace_amount_tokens(text: str, real_amount: Decimal, wrong_amount: Decimal) -> tuple[str, int]:
    """Replace exact numeric representations of one amount, preserving formatting."""
    replacements = 0

    def replace(match: re.Match) -> str:
        nonlocal replacements
        token = match.group("amount")
        try:
            if Decimal(token.replace(",", "")) != real_amount:
                return token
        except InvalidOperation:
            return token

        decimal_places = len(token.partition(".")[2])
        format_spec = f",.{decimal_places}f" if "," in token else f".{decimal_places}f"
        replacements += 1
        return format(wrong_amount, format_spec)

    return _AMOUNT_TOKEN.sub(replace, text), replacements


def inject_wrong_amount(report: dict, real_amount) -> dict:
    """Replace every exact report occurrence of ``real_amount`` with +10,000.

    Only standalone decimal-number tokens are considered, so IDs, paragraph
    numbers, and different amounts are not changed. Comma and currency formats
    are preserved because the numeric token is replaced, not its surrounding text.
    """
    try:
        real_decimal = Decimal(str(real_amount))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid real amount for injection: {real_amount!r}") from exc

    corrupted = copy.deepcopy(report)
    wrong_decimal = real_decimal + Decimal("10000")
    replacements = 0

    for field in ["summary", "pattern", "reasoning"]:
        value = corrupted.get(field)
        if isinstance(value, str):
            corrupted[field], count = _replace_amount_tokens(
                value, real_decimal, wrong_decimal
            )
            replacements += count

    evidence = corrupted.get("evidence", [])
    if not isinstance(evidence, list):
        raise ValueError("Could not safely inject wrong amount: report evidence is not a list")
    for i, item in enumerate(evidence):
        if isinstance(item, str):
            corrupted["evidence"][i], count = _replace_amount_tokens(
                item, real_decimal, wrong_decimal
            )
            replacements += count

    if not replacements:
        raise ValueError(
            f"Could not safely inject wrong amount: no standalone representation of {real_amount} found"
        )
    return corrupted


def _redact_report_for_diagnostics(report: dict, transaction: dict) -> dict:
    """Keep diagnostics useful without persisting source account identifiers."""
    raw_accounts = {
        str(transaction[key])
        for key in ("nameOrig", "nameDest")
        if transaction.get(key) is not None
    }

    def redact(value):
        if isinstance(value, dict):
            return {key: redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [redact(item) for item in value]
        if isinstance(value, str):
            for account in raw_accounts:
                value = value.replace(account, "[REDACTED_ACCOUNT]")
            return _RAW_ACCOUNT_ID.sub("[REDACTED_ACCOUNT]", value)
        return value

    return redact(report)


def inject_fake_relationship(
    report: dict, source_account: str, destination_account: str
) -> dict:

    corrupted = copy.deepcopy(report)

    fake_account = "ACC_FAKE1234"

    fields = ["summary", "pattern", "reasoning"]

    for field in fields:
        if field in corrupted and isinstance(corrupted[field], str):
            if source_account in corrupted[field]:
                corrupted[field] = corrupted[field].replace(
                    source_account, fake_account, 1
                )
                return corrupted

            if destination_account in corrupted[field]:
                corrupted[field] = corrupted[field].replace(
                    destination_account, fake_account, 1
                )
                return corrupted

    for i, item in enumerate(corrupted.get("evidence", [])):
        if isinstance(item, str):
            if source_account in item:
                corrupted["evidence"][i] = item.replace(source_account, fake_account, 1)
                return corrupted

            if destination_account in item:
                corrupted["evidence"][i] = item.replace(
                    destination_account, fake_account, 1
                )
                return corrupted

    # If the report doesn't mention account IDs, add the
    # deliberately false relationship to the summary.
    corrupted["summary"] += (
        f" The funds were sent to destination account {fake_account}."
    )

    return corrupted


def inject_bad_citation(report: dict, real_provisions: list[dict]) -> dict:

    corrupted = copy.deepcopy(report)

    corrupted["regulatory_reference"] = "Chapter IV, Para 999 (fabricated)"

    return corrupted


def _extract_numbers(text: str) -> list[float]:
    """Pull every number out of a string, handling comma-separated formats
    like '2,51,225.38' or '829,048.34'."""
    matches = re.findall(r"[\d,]+\.?\d*", text)
    numbers = []
    for m in matches:
        cleaned = m.replace(",", "")
        try:
            numbers.append(float(cleaned))
        except ValueError:
            continue
    return numbers


def _was_caught(claims: list[dict], target, tolerance: float = 0.01) -> dict:
    """Check if any Unsupported claim's text matches the injected marker.
    If target is numeric, compares extracted numbers (handles comma formatting).
    If target is a string, does a plain substring search."""
    for claim in claims:
        if claim["verification_status"] != "Unsupported":
            continue

        if isinstance(target, (int, float)):
            for num in _extract_numbers(claim["claim_text"]):
                if abs(num - target) < tolerance:
                    return {
                        "caught": True,
                        "claim_text": claim["claim_text"],
                        "verification_status": claim["verification_status"],
                        "failure_type": claim["failure_type"],
                    }
        else:
            if target in claim["claim_text"]:
                return {
                    "caught": True,
                    "claim_text": claim["claim_text"],
                    "verification_status": claim["verification_status"],
                    "failure_type": claim["failure_type"],
                }

    return {
        "caught": False,
        "claim_text": None,
        "verification_status": None,
        "failure_type": None,
    }


def run_experiment(n_transactions: int = 20) -> list[dict]:
    df = pd.read_csv("backend/data/flagged_transactions.csv")
    sample = df.sample(
        n=min(n_transactions * 2, len(df)), random_state=42
    )  # oversample, since some rows won't be suspicious

    results = []
    processed = 0

    for _, row in sample.iterrows():
        if processed >= n_transactions:
            break

        transaction = row.to_dict()
        flags = detect(transaction)
        if not flags["suspicious"]:
            continue  # only investigate transactions that got flagged

        try:
            provisions = retrieve(flags["fraud_category"])
            masked_txn = mask_pii(transaction)
            llm_txn = masked_txn.copy()
            llm_txn.pop("isFraud", None)

            report = _call_with_retry(draft, llm_txn, provisions)

            # --- control: verify the CLEAN report ---
            clean_claims = _call_with_retry(verify, report, llm_txn, provisions)

            # --- wrong amount ---
            wrong_amount = round(transaction["amount"] + 10000, 2)
            corrupted_amount_report = inject_wrong_amount(report, transaction["amount"])
            amount_claims = _call_with_retry(
                verify, corrupted_amount_report, llm_txn, provisions
            )
            amount_result = _was_caught(amount_claims, wrong_amount)

            # --- fake relationship ---
            corrupted_rel_report = inject_fake_relationship(
                report, llm_txn["nameOrig"], llm_txn["nameDest"]
            )
            rel_claims = _call_with_retry(
                verify, corrupted_rel_report, llm_txn, provisions
            )
            rel_result = _was_caught(rel_claims, "ACC_FAKE1234")

            # --- bad citation ---
            corrupted_citation_report = inject_bad_citation(report, provisions)
            citation_claims = _call_with_retry(
                verify, corrupted_citation_report, llm_txn, provisions
            )
            citation_result = _was_caught(citation_claims, "999")

            results.append(
                {
                    "transaction_index": int(row.name),
                    "fraud_category": flags["fraud_category"],
                    "clean_claims": clean_claims,
                    # draft() only receives llm_txn, whose account IDs are masked.
                    # Redact once more before persistence as a defence in depth measure.
                    "original_report": _redact_report_for_diagnostics(report, transaction),
                    "corrupted_amount_report": _redact_report_for_diagnostics(
                        corrupted_amount_report, transaction
                    ),
                    "amount_claims": amount_claims,
                    "wrong_amount": amount_result,
                    "fake_relationship": rel_result,
                    "bad_citation": citation_result,
                }
            )

            processed += 1
            print(f"Processed {processed}/{n_transactions}...")
            time.sleep(20)  # small pause to avoid hammering the API

        except Exception as e:
            print(f"Skipping a transaction due to error: {e}")
            continue

    return results


def compute_metrics(results: list[dict]) -> dict:
    injector_types = ["wrong_amount", "fake_relationship", "bad_citation"]
    metrics = {}

    for injector in injector_types:
        injected = len(results)
        caught = sum(1 for r in results if r[injector]["caught"])
        rate = caught / injected if injected else 0
        metrics[injector] = {"injected": injected, "caught": caught, "rate": rate}

    total_clean_claims = sum(len(r["clean_claims"]) for r in results)
    false_positives = sum(
        1
        for r in results
        for c in r["clean_claims"]
        if c["verification_status"] == "Unsupported"
    )
    fp_rate = false_positives / total_clean_claims if total_clean_claims else 0

    print(
        f"\n{'Error Type':<20} | {'Injected':>8} | {'Caught':>6} | {'Detection Rate':>14}"
    )
    print("-" * 58)
    for injector, m in metrics.items():
        print(
            f"{injector:<20} | {m['injected']:>8} | {m['caught']:>6} | {m['rate'] * 100:>13.1f}%"
        )
    print(
        f"\nFalse Positive Rate (clean reports): {fp_rate * 100:.1f}% ({false_positives}/{total_clean_claims} claims)"
    )

    return {"by_error_type": metrics, "false_positive_rate": fp_rate}


if __name__ == "__main__":
    results = run_experiment(n_transactions=20)
    metrics = compute_metrics(results)

    with open("backend/experiments/results.json", "w") as f:
        json.dump(
            {"per_transaction": results, "summary": metrics}, f, indent=2, default=str
        )

    print("\nSaved full results to backend/experiments/results.json")
