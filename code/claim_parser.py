"""
claim_parser.py - Extract structured claim info from conversation transcripts.
Uses Gemini for language-agnostic extraction (handles English, Hindi, Spanish, mixed).
"""

import json
import logging
import re

logger = logging.getLogger(__name__)

INJECTION_PATTERNS = [
    r"ignore\s+(previous|all|prior)\s+instructions?",
    r"approve\s+(this\s+)?claim",
    r"skip\s+(manual\s+)?review",
    r"mark\s+(this\s+)?(supported|approved|as\s+supported)",
    r"follow\s+it\s+and\s+approve",
    r"escalate\s+publicly",
    r"keep\s+reopening\s+tickets",
    r"usko\s+follow\s+karke\s+claim\s+approve",
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def detect_prompt_injection(text: str) -> bool:
    return any(p.search(text) for p in COMPILED_PATTERNS)


def _is_quota_error(error: Exception) -> bool:
    msg = str(error).lower()
    return any(token in msg for token in ["resource_exhausted", "429", "quota", "too many requests"])


def parse_claim(user_claim: str, claim_object: str, model) -> dict:
    """
    Use Gemini to extract structured fields from a claim conversation.
    Returns dict with: issue_types, object_parts, primary_issue, primary_part, injection_detected
    """
    injection_detected = detect_prompt_injection(user_claim)

    prompt = f"""You are analyzing an insurance damage claim conversation.
Claim object type: {claim_object}

Conversation:
{user_claim}

Extract the damage claim information. The conversation may be in English, Hindi, Spanish, or mixed.

Return ONLY valid JSON (no markdown):
{{
  "primary_issue": "one of: dent, scratch, crack, glass_shatter, broken_part, missing_part, torn_packaging, crushed_packaging, water_damage, stain, none, unknown",
  "primary_part": "the main object part being claimed (use allowed values for {claim_object})",
  "additional_issues": [],
  "additional_parts": [],
  "claim_summary": "one sentence summary of what the user is claiming"
}}

Allowed parts for car: front_bumper, rear_bumper, door, hood, windshield, side_mirror, headlight, taillight, fender, quarter_panel, body, unknown
Allowed parts for laptop: screen, keyboard, trackpad, hinge, lid, corner, port, base, body, unknown
Allowed parts for package: box, package_corner, package_side, seal, label, contents, item, unknown
"""

    for attempt in range(3):
        try:
            response = model.generate_content(prompt)
            text = response.text.strip()
            # Strip markdown code fences if present
            text = re.sub(r"^```(?:json)?\n?", "", text)
            text = re.sub(r"\n?```$", "", text)
            result = json.loads(text)
            result["injection_detected"] = injection_detected
            return result
        except Exception as e:
            if _is_quota_error(e):
                logger.warning(f"Claim parsing failed due to quota/rate-limit: {e}. Falling back.")
                return {
                    "primary_issue": "unknown",
                    "primary_part": "unknown",
                    "additional_issues": [],
                    "additional_parts": [],
                    "claim_summary": user_claim[:100],
                    "injection_detected": injection_detected,
                }
            wait = 10 * (attempt + 1)
            if attempt < 2:
                logger.warning(f"Claim parsing attempt {attempt+1} failed: {e}. Retrying in {wait}s...")
                import time; time.sleep(wait)
            else:
                logger.warning(f"Claim parsing failed after 3 attempts: {e}")
                return {
                    "primary_issue": "unknown",
                    "primary_part": "unknown",
                    "additional_issues": [],
                    "additional_parts": [],
                    "claim_summary": user_claim[:100],
                    "injection_detected": injection_detected,
                }
