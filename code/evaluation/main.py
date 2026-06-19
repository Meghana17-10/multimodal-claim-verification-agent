"""
evaluation/main.py - Evaluate Strategy A vs Strategy B on sample_claims.csv.

Strategy A: Image-only  (no claim text, no history)
Strategy B: Full pipeline (claim + images + history + rules)  ← selected for output.csv

Both use 1 Gemini call per row.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, accuracy_score

sys.path.insert(0, str(Path(__file__).parent.parent))

from image_analyzer import analyze_claim
from risk_engine import compute_risk_flags
from evidence_validator import validate_evidence
from decision_engine import decide
from utils import (
    setup_logging,
    load_user_history,
    load_evidence_requirements,
    parse_image_paths,
    resolve_image_path,
    get_gemini_model,
)

setup_logging()
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent.parent
DATASET_DIR = BASE_DIR / "dataset"
SAMPLE_CSV = DATASET_DIR / "sample_claims.csv"
HISTORY_CSV = DATASET_DIR / "user_history.csv"
REQS_CSV = DATASET_DIR / "evidence_requirements.csv"
REPORT_PATH = Path(__file__).parent / "evaluation_report.md"

ROW_DELAY = float(os.environ.get("ROW_DELAY_SECONDS", "7"))


def _resolve_paths(raw: str) -> list[str]:
    return [resolve_image_path(p, str(DATASET_DIR)) for p in parse_image_paths(raw)]


# ── Strategy A: image-only (blank claim context) ──────────────────────────────

def strategy_a_predict(row: dict, model) -> str:
    paths = _resolve_paths(row["image_paths"])
    # Send images with no claim text so Gemini judges purely on visual content
    result = analyze_claim("No claim text provided.", row["claim_object"], paths, model)
    imgs = result.get("images", [])
    part_visible = any(i.get("claimed_part_visible") or i.get("claimed_object_visible") for i in imgs)
    damage_visible = any(i.get("damage_visible") for i in imgs)
    if not part_visible:
        return "not_enough_information"
    return "supported" if damage_visible else "not_enough_information"


# ── Strategy B: full pipeline ─────────────────────────────────────────────────

def strategy_b_predict(row: dict, user_history: dict, evidence_reqs: list, model) -> str:
    paths = _resolve_paths(row["image_paths"])
    result = analyze_claim(row["user_claim"], row["claim_object"], paths, model)

    claimed_issue = result.get("primary_issue", "unknown")
    claimed_part = result.get("primary_part", "unknown")
    injection = result.get("injection_detected", False)
    imgs = result.get("images", [])

    history = user_history.get(row["user_id"], {})
    risk_flags = compute_risk_flags(history, imgs, injection, result)
    evidence_met, _ = validate_evidence(row["claim_object"], claimed_part, claimed_issue, imgs, evidence_reqs)
    decision = decide(claimed_issue, claimed_part, row["claim_object"], imgs, evidence_met, risk_flags)
    return decision["claim_status"]


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, name) -> dict:
    labels = ["supported", "contradicted", "not_enough_information"]
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    macro = report.get("macro avg", {})
    logger.info(f"{name}: accuracy={acc:.3f}  macro-F1={macro.get('f1-score',0):.3f}")
    return {
        "strategy": name,
        "accuracy": round(acc, 4),
        "macro_precision": round(macro.get("precision", 0), 4),
        "macro_recall": round(macro.get("recall", 0), 4),
        "macro_f1": round(macro.get("f1-score", 0), 4),
        "per_class": {k: v for k, v in report.items() if k in labels},
    }


# ── Report ────────────────────────────────────────────────────────────────────

def write_report(ma, mb, n_sample, n_test, rt_a, rt_b):
    n_imgs_sample, n_imgs_test = 30, 82
    report = f"""# Evaluation Report

## Overview
Evaluated on `dataset/sample_claims.csv` ({n_sample} labeled rows).
Final predictions for `dataset/claims.csv` ({n_test} rows).

---

## API Call Strategy
**1 Gemini call per row** (claim text + all images in a single request).
- Sample set: {n_sample} calls  |  Test set: {n_test} calls
- Free tier: 10 RPM — safe at 1 call per {ROW_DELAY}s (~{60/ROW_DELAY:.0f} rows/min)

---

## Strategy A — Image-Only

| Metric | Value |
|---|---|
| Accuracy | {ma['accuracy']} |
| Macro Precision | {ma['macro_precision']} |
| Macro Recall | {ma['macro_recall']} |
| Macro F1 | {ma['macro_f1']} |

Runtime: ~{rt_a:.0f}s for {n_sample} rows  
Limitation: Without claim context the model cannot detect issue mismatches, producing false `supported` results.

---

## Strategy B — Full Pipeline ✓ (used for output.csv)

| Metric | Value |
|---|---|
| Accuracy | {mb['accuracy']} |
| Macro Precision | {mb['macro_precision']} |
| Macro Recall | {mb['macro_recall']} |
| Macro F1 | {mb['macro_f1']} |

Runtime: ~{rt_b:.0f}s for {n_sample} rows

---

## Operational Analysis

| Item | Sample | Test |
|---|---|---|
| Gemini API calls | {n_sample} | {n_test} |
| Images processed | ~{n_imgs_sample} | {n_imgs_test} |
| Approx input tokens | ~{n_sample*800:,} | ~{n_test*800:,} |
| Approx output tokens | ~{n_sample*300:,} | ~{n_test*300:,} |
| Est. cost (Flash pricing) | <$0.01 | ~$0.05 |
| Runtime @ {ROW_DELAY}s/row | ~{n_sample*ROW_DELAY/60:.1f} min | ~{n_test*ROW_DELAY/60:.1f} min |

**Rate limit**: 10 RPM free tier. At 1 call/row with {ROW_DELAY}s delay = ~{60/ROW_DELAY:.0f} RPM — stays under limit.  
**Retries**: 3 attempts with 15s/30s backoff per call.  
**Scaling**: On paid tier (1000 RPM), drop `ROW_DELAY_SECONDS=0` and use `ThreadPoolExecutor(max_workers=8)` for ~8× throughput.

---

## Per-Class Metrics — Strategy B

```json
{json.dumps(mb['per_class'], indent=2)}
```
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    logger.info(f"Report written → {REPORT_PATH}")


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    sample_df = pd.read_csv(SAMPLE_CSV)
    claims_df = pd.read_csv(DATASET_DIR / "claims.csv")
    user_history = load_user_history(str(HISTORY_CSV))
    evidence_reqs = load_evidence_requirements(str(REQS_CSV))
    model = get_gemini_model()

    y_true = sample_df["claim_status"].tolist()
    preds_a, preds_b = [], []

    logger.info("=== Strategy A (image-only) ===")
    t0 = time.time()
    for idx, row in sample_df.iterrows():
        try:
            pred = strategy_a_predict(row.to_dict(), model)
        except Exception as e:
            logger.warning(f"A row {idx}: {e}")
            pred = "not_enough_information"
        preds_a.append(pred)
        logger.info(f"A [{idx+1}/{len(sample_df)}] true={y_true[idx]}  pred={pred}")
        if idx < len(sample_df) - 1:
            time.sleep(ROW_DELAY)
    rt_a = time.time() - t0

    logger.info("=== Strategy B (full pipeline) ===")
    t0 = time.time()
    for idx, row in sample_df.iterrows():
        try:
            pred = strategy_b_predict(row.to_dict(), user_history, evidence_reqs, model)
        except Exception as e:
            logger.warning(f"B row {idx}: {e}")
            pred = "not_enough_information"
        preds_b.append(pred)
        logger.info(f"B [{idx+1}/{len(sample_df)}] true={y_true[idx]}  pred={pred}")
        if idx < len(sample_df) - 1:
            time.sleep(ROW_DELAY)
    rt_b = time.time() - t0

    ma = compute_metrics(y_true, preds_a, "Strategy A")
    mb = compute_metrics(y_true, preds_b, "Strategy B")
    write_report(ma, mb, len(sample_df), len(claims_df), rt_a, rt_b)

    print(f"\nStrategy A  accuracy={ma['accuracy']}  macro-F1={ma['macro_f1']}")
    print(f"Strategy B  accuracy={mb['accuracy']}  macro-F1={mb['macro_f1']}")
    print(f"Report → {REPORT_PATH}")


if __name__ == "__main__":
    run()
