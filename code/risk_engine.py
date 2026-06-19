"""
risk_engine.py - Derive risk_flags from user history and image analysis observations.
"""

import logging

logger = logging.getLogger(__name__)


def compute_risk_flags(
    user_history: dict,
    image_results: list[dict],
    injection_detected: bool,
    claim_parsed: dict,
) -> list[str]:
    """
    Aggregate risk flags from all sources. Returns list of unique flag strings.
    """
    flags = set()

    # --- User history flags ---
    history_flags_raw = user_history.get("history_flags", "none") if user_history else "none"
    for flag in history_flags_raw.split(";"):
        flag = flag.strip()
        if flag and flag != "none":
            flags.add(flag)

    # Heuristic: excessive rejected claims
    if user_history:
        rejected = int(user_history.get("rejected_claim", 0) or 0)
        total = int(user_history.get("past_claim_count", 0) or 0)
        last_90 = int(user_history.get("last_90_days_claim_count", 0) or 0)
        if total > 0 and rejected / total >= 0.4 and rejected >= 3:
            flags.add("user_history_risk")
        if last_90 >= 5:
            flags.add("user_history_risk")
            flags.add("manual_review_required")

    # --- Image-level flags ---
    for img in image_results:
        quality = img.get("image_quality", "good")
        if quality == "blurry":
            flags.add("blurry_image")
        elif quality == "low_light":
            flags.add("low_light_or_glare")
        elif quality in ("obstructed", "cropped"):
            flags.add("cropped_or_obstructed")

        risk_obs = (img.get("risk_observations") or "").lower()
        if any(kw in risk_obs for kw in ["instruction", "approve", "text", "screenshot", "non-original", "non_original"]):
            flags.add("text_instruction_present")
        if "screenshot" in risk_obs or "non-original" in risk_obs:
            flags.add("non_original_image")
        if "manipulat" in risk_obs or "edited" in risk_obs:
            flags.add("possible_manipulation")

        if not img.get("claimed_object_visible", True):
            flags.add("wrong_object")
        if not img.get("claimed_part_visible", True) and img.get("claimed_object_visible", False):
            flags.add("wrong_angle")

    # --- Claim-level flags ---
    if injection_detected:
        flags.add("text_instruction_present")

    return sorted(flags) if flags else ["none"]
