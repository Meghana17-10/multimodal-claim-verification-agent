"""
main.py - Orchestrator entry point.

1 Gemini API call per row (claim text + all images in one request).
44 rows = 44 total calls — well within free-tier 10 RPM at ~15s/row.

Usage:
    cd code && python main.py

Writes: output.csv at project root.
"""

import logging
import os
import time
from pathlib import Path

import pandas as pd

from image_analyzer import analyze_claim
from risk_engine import compute_risk_flags
from evidence_validator import validate_evidence, check_valid_image
from decision_engine import decide
from utils import (
    setup_logging,
    load_user_history,
    load_evidence_requirements,
    parse_image_paths,
    normalize_output,
    resolve_image_path,
    get_gemini_model,
    OUTPUT_COLUMNS,
)

# Fix Windows console Unicode crash (arrow character)
import sys
if sys.stdout.encoding and sys.stdout.encoding.lower() in ("cp1252", "ascii"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

setup_logging()
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
DATASET_DIR = BASE_DIR / "dataset"
CLAIMS_CSV = DATASET_DIR / "claims.csv"
HISTORY_CSV = DATASET_DIR / "user_history.csv"
REQS_CSV = DATASET_DIR / "evidence_requirements.csv"
OUTPUT_CSV = BASE_DIR / "output.csv"

# Groq is fast — no delay needed. Gemini free tier needs ~7s.
ROW_DELAY_SECONDS = float(os.environ.get("ROW_DELAY_SECONDS", "1" if os.environ.get("GROQ_API_KEY") else "7"))


def process_claim(row: dict, user_history: dict, evidence_reqs: list, model) -> dict:
    user_id = row["user_id"]
    claim_object = row["claim_object"]
    user_claim = row["user_claim"]
    raw_paths = row["image_paths"]

    logger.info(f"Processing {user_id} | object={claim_object}")

    # Resolve image paths relative to dataset root
    image_paths_raw = parse_image_paths(raw_paths)
    image_paths = [resolve_image_path(p, str(DATASET_DIR)) for p in image_paths_raw]

    # --- Single Gemini call: parse claim + analyze all images ---
    result = analyze_claim(user_claim, claim_object, image_paths, model)

    claimed_issue = result.get("primary_issue", "unknown")
    claimed_part = result.get("primary_part", "unknown")
    injection_detected = result.get("injection_detected", False)
    image_results = result.get("images", [])

    # --- Risk flags ---
    history = user_history.get(user_id, {})
    risk_flags = compute_risk_flags(history, image_results, injection_detected, result)

    # --- Evidence validation ---
    evidence_met, evidence_reason = validate_evidence(
        claim_object, claimed_part, claimed_issue, image_results, evidence_reqs
    )

    # --- Valid image ---
    valid_image = check_valid_image(image_results)

    # --- Decision ---
    decision = decide(
        claimed_issue, claimed_part, claim_object, image_results, evidence_met, risk_flags
    )

    # --- Annotate multi-part claims in justification ---
    additional_parts = result.get("additional_parts", [])
    additional_issues = result.get("additional_issues", [])
    if additional_parts or additional_issues:
        secondary = ", ".join(
            f"{iss} ({pt})" if iss else pt
            for pt, iss in zip(
                additional_parts or additional_issues,
                additional_issues + [""] * len(additional_parts),
            )
        )
        decision["claim_status_justification"] += (
            f" Additional claimed part(s) not separately evaluated: {secondary}."
        )

    # --- Escalate flags based on decision ---
    flags_set = set(risk_flags) - {"none"}
    if (
        "user_history_risk" in flags_set
        or "text_instruction_present" in flags_set
        or decision["claim_status"] == "contradicted"
    ):
        flags_set.add("manual_review_required")
    if (
        decision["claim_status"] == "contradicted"
        and decision.get("issue_type") not in ("unknown", "none", claimed_issue)
    ):
        flags_set.add("claim_mismatch")

    final_flags = ";".join(sorted(flags_set)) if flags_set else "none"

    out = {
        "user_id": user_id,
        "image_paths": raw_paths,
        "user_claim": user_claim,
        "claim_object": claim_object,
        "evidence_standard_met": evidence_met,
        "evidence_standard_met_reason": evidence_reason,
        "risk_flags": final_flags,
        "issue_type": decision["issue_type"],
        "object_part": decision["object_part"],
        "claim_status": decision["claim_status"],
        "claim_status_justification": decision["claim_status_justification"],
        "supporting_image_ids": decision["supporting_image_ids"],
        "valid_image": valid_image,
        "severity": decision["severity"],
    }
    return normalize_output(out)


def run(claims_path: Path = CLAIMS_CSV, output_path: Path = OUTPUT_CSV):
    logger.info("Loading data files...")
    claims_df = pd.read_csv(claims_path)
    user_history = load_user_history(str(HISTORY_CSV))
    evidence_reqs = load_evidence_requirements(str(REQS_CSV))

    logger.info("Initializing Gemini model...")
    model = get_gemini_model()

    results = []
    total = len(claims_df)

    for idx, row in claims_df.iterrows():
        start = time.time()
        try:
            result = process_claim(row.to_dict(), user_history, evidence_reqs, model)
        except Exception as e:
            logger.error(f"Row {idx} failed: {e}", exc_info=True)
            result = _fallback_row(row.to_dict())
        results.append(result)

        elapsed = time.time() - start
        logger.info(f"[{idx+1}/{total}] {result['user_id']} -> {result['claim_status']} ({elapsed:.1f}s)")

        # Pace to stay under 10 RPM (one call per row)
        remaining = ROW_DELAY_SECONDS - elapsed
        if idx < total - 1 and remaining > 0:
            time.sleep(remaining)

    output_df = pd.DataFrame(results, columns=OUTPUT_COLUMNS)
    output_df.to_csv(output_path, index=False)
    logger.info(f"Done. Output -> {output_path}  ({len(output_df)} rows)")


def _fallback_row(row: dict) -> dict:
    return normalize_output({
        "user_id": row.get("user_id", ""),
        "image_paths": row.get("image_paths", ""),
        "user_claim": row.get("user_claim", ""),
        "claim_object": row.get("claim_object", ""),
        "evidence_standard_met": False,
        "evidence_standard_met_reason": "Processing error.",
        "risk_flags": "manual_review_required",
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": "System error during processing.",
        "supporting_image_ids": "none",
        "valid_image": False,
        "severity": "unknown",
    })


if __name__ == "__main__":
    run()
