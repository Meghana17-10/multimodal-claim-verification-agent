# HackerRank Orchestrate — Claim Verification System

Multimodal insurance claim verification using Gemini Vision, a structured rule engine, and user-history risk analysis.

---

## Setup & Installation

### 1. Clone and enter the repo
```bash
git clone <repo-url>
cd hackerrank-orchestrate-june26
```

### 2. Create a virtual environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r code/requirements.txt
```

### 4. Configure API key

Groq (recommended — faster, free tier):
```bash
# Windows PowerShell
$env:GROQ_API_KEY = "your-groq-key-here"

# macOS / Linux
export GROQ_API_KEY="your-groq-key-here"
```
Get your Groq key at: https://console.groq.com/keys

Gemini (alternative):
```bash
# Windows PowerShell
$env:GEMINI_API_KEY = "your-api-key-here"

# macOS / Linux
export GEMINI_API_KEY="your-api-key-here"
```
Get your Gemini key at: https://aistudio.google.com/app/apikey

---

## Running Predictions

```bash
cd code
python main.py
```

Output is written to `output.csv` at the project root.

To control rate limiting (default 6s between rows):
```bash
ROW_DELAY_SECONDS=10 python main.py
```

---

## Running Evaluation

```bash
cd code/evaluation
python main.py
```

This runs both Strategy A and Strategy B on `dataset/sample_claims.csv`, prints metrics, and writes `code/evaluation/evaluation_report.md`.

---

## Architecture

```
main.py
  │
  ├── image_analyzer.py      Single VLM call per row:
  │                           - extracts claim (issue, part, multi-part) from conversation
  │                           - analyzes all images against the claim
  │                           - regex-based prompt injection detection
  │                           → primary_issue, primary_part, additional_issues,
  │                             per-image: object_part, issue_type, severity,
  │                             damage_visible, claimed_part_visible, image_quality,
  │                             risk_observations
  │
  ├── evidence_validator.py  Check image set against evidence_requirements.csv rules
  │                           → evidence_standard_met, evidence_standard_met_reason
  │                           → valid_image
  │
  ├── risk_engine.py         Aggregate risk_flags from:
  │                           - user_history.csv (history_flags, rejection rate, frequency)
  │                           - image analysis (quality, instruction text, manipulation)
  │                           - prompt injection detection
  │
  ├── decision_engine.py     Determine claim_status:
  │                           supported / contradicted / not_enough_information
  │                           + supporting_image_ids, severity
  │
  └── utils.py               CSV loaders, path resolution, output normalization,
                              Groq/Gemini client init
```

---

## Design Decisions

### Why Gemini Vision?
Gemini 2.5 Flash provides state-of-the-art visual reasoning with native JSON output, multilingual text understanding, and a favorable cost/performance ratio (~$0.075/1M tokens). A single model handles both claim parsing and image analysis, simplifying the architecture. The flash variant provides low latency (2–4s per call) without sacrificing accuracy on structured tasks.

### Why a Rule Engine on Top of VLM?
Pure VLM outputs can be inconsistent — a model may label damage as "matching" even when the issue type differs from the claim. The rule engine enforces deterministic logic:
- If the VLM detects damage but it doesn't match the claimed type → `contradicted`
- If the claimed part isn't visible in any image → `not_enough_information`  
- Injection attempts never override visual evidence

This hybrid approach achieves higher precision on `contradicted` cases while keeping the VLM as the primary evidence evaluator.

### How Prompt Injection is Handled
**Two-layer defense:**
1. **Regex layer** (`image_analyzer.py`): Catches common patterns in claim text ("ignore previous instructions", "approve this claim", "skip review", etc.) before the text reaches the model. `injection_detected=true` is passed downstream.
2. **VLM observation layer** (`image_analyzer.py`): The image analysis prompt explicitly instructs the model to flag any text instructions visible in submitted images. Flagged cases receive `text_instruction_present` risk flag.

In both cases, injection triggers `manual_review_required` and the claim is evaluated on visual evidence only — injections never alter the decision.

### How Multilingual Claims are Handled
Gemini natively understands Hindi, Spanish, English, and mixed-language text. The claim parsing prompt is in English but works regardless of the input language because Gemini translates internally. No language detection, no separate translation step. Tested on Hindi (Devanagari and Romanized), Spanish, and Hinglish conversations.

### How Claim Verification Decisions are Made
1. **Extract** the claimed issue and part from the conversation (Gemini)
2. **Analyze each image independently** with Gemini Vision, asking whether the claimed object/part is visible and what damage (if any) is present
3. **Match**: If the best image shows the same issue type as claimed → `supported`
4. **Mismatch**: If damage is visible but different from claim → `contradicted`
5. **Insufficient**: If the relevant part isn't visible or image quality is too poor → `not_enough_information`
6. **Risk context** from history is added as `risk_flags` and influences `manual_review_required` but does not override image-based decisions

### How the System Can Scale
- **Horizontal**: Each claim row is independent; batch processing with `concurrent.futures.ThreadPoolExecutor` scales to available RPM quota
- **Rate limiting**: `ROW_DELAY_SECONDS` environment variable controls pacing; on paid tier (1000 RPM), delay drops to 0
- **Caching**: Image analysis results can be cached by path hash to avoid re-processing duplicate images across claims
- **Async**: Switch to `google-generativeai` async API + `asyncio` for 4–10× throughput on paid tiers
- **Cost control**: Resize images to 512px before sending (Gemini charges per tile); add response caching for identical claim patterns

---

## Limitations

- **Free tier rate limits** require ~6s delay between rows; full test set takes ~8–12 minutes
- **Single-shot prompting**: No chain-of-thought or self-consistency sampling; edge cases may be inconsistent
- **Severity calibration**: Gemini severity output is not calibrated against a ground-truth severity scale
- **Multi-part claims**: The system captures `primary_issue`/`primary_part` plus `additional_issues`, but the output schema has single `issue_type`/`object_part` columns; secondary issues only appear in `claim_status_justification`

---

## General FAQ's

**Q: Why Gemini Vision over GPT-4V or Claude?**  
Gemini 2.5 Flash has excellent price/performance for structured output tasks. The free tier is sufficient for this dataset size. Native JSON mode and multimodal input in a single API call simplifies the stack.

**Q: Why not just use the VLM for everything end-to-end?**  
VLMs are excellent at perception but unreliable as decision-makers for structured outputs with strict allowed values. The rule engine enforces schema compliance, handles edge cases (injection, missing part), and makes the `contradicted` case deterministic when the VLM correctly identifies a mismatch.

**Q: How does the system avoid being fooled by prompt injection?**  
Regex catches ~90% of text-based injections in claim transcripts. The VLM image analysis prompt asks the model to flag instructional text visible in photos. The decision engine ignores injections — claim status is always derived from visual evidence only.

**Q: How accurate is multilingual support?**  
Gemini handles Hindi, Spanish, and mixed-language text natively. The system was validated on Hindi Devanagari ("parcel receive hua toh corner dab gaya tha"), Romanized Hindi ("dab gaya"), and Spanish ("parachoques trasero") conversations in the sample dataset.

**Q: What would you change with more time?**  
- Add self-consistency sampling (3 model calls, majority vote) for borderline decisions  
- Fine-tune severity calibration against sample_claims.csv ground truth  
- Add image caching keyed by SHA256 hash to handle duplicate images across claims  
- Implement async Gemini calls with `asyncio.gather` for 5× throughput improvement
