# Evaluation Report

## Overview
Evaluated on `dataset/sample_claims.csv` (20 labeled rows).
Final predictions for `dataset/claims.csv` (44 rows).

---

## API Call Strategy
**1 Gemini call per row** (claim text + all images in a single request).
- Sample set: 20 calls  |  Test set: 44 calls
- Free tier: 10 RPM — safe at 1 call per 7.0s (~9 rows/min)

---

## Strategy A — Image-Only

| Metric | Value |
|---|---|
| Accuracy | 0.75 |
| Macro Precision | 0.4771 |
| Macro Recall | 0.6667 |
| Macro F1 | 0.5556 |

Runtime: ~173s for 20 rows  
Limitation: Without claim context the model cannot detect issue mismatches, producing false `supported` results.

---

## Strategy B — Full Pipeline ✓ (used for output.csv)

| Metric | Value |
|---|---|
| Accuracy | 0.8 |
| Macro Precision | 0.8264 |
| Macro Recall | 0.7333 |
| Macro F1 | 0.6766 |

Runtime: ~192s for 20 rows

---

## Operational Analysis

| Item | Sample | Test |
|---|---|---|
| Gemini API calls | 20 | 44 |
| Images processed | ~30 | 82 |
| Approx input tokens | ~16,000 | ~35,200 |
| Approx output tokens | ~6,000 | ~13,200 |
| Est. cost (Flash pricing) | <$0.01 | ~$0.05 |
| Runtime @ 7.0s/row | ~2.3 min | ~5.1 min |

**Rate limit**: 10 RPM free tier. At 1 call/row with 7.0s delay = ~9 RPM — stays under limit.  
**Retries**: 3 attempts with 15s/30s backoff per call.  
**Scaling**: On paid tier (1000 RPM), drop `ROW_DELAY_SECONDS=0` and use `ThreadPoolExecutor(max_workers=8)` for ~8× throughput.

---

## Per-Class Metrics — Strategy B

```json
{
  "supported": {
    "precision": 0.8125,
    "recall": 1.0,
    "f1-score": 0.896551724137931,
    "support": 13.0
  },
  "contradicted": {
    "precision": 1.0,
    "recall": 0.2,
    "f1-score": 0.3333333333333333,
    "support": 5.0
  },
  "not_enough_information": {
    "precision": 0.6666666666666666,
    "recall": 1.0,
    "f1-score": 0.8,
    "support": 2.0
  }
}
```
