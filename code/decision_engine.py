"""
decision_engine.py - Determine claim_status, severity, and supporting images.

Decision logic (images are the primary source of truth):
  supported            - best image evidence matches claimed issue + part
  contradicted         - relevant part visible, no matching damage, or wrong damage
  not_enough_information - part not visible / image quality too poor to decide
"""

import logging

logger = logging.getLogger(__name__)

SEVERITY_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3, "unknown": -1}


def decide(
    claimed_issue: str,
    claimed_part: str,
    claim_object: str,
    image_results: list[dict],
    evidence_standard_met: bool,
    risk_flags: list[str],
) -> dict:
    """
    Returns:
      claim_status, claim_status_justification, supporting_image_ids,
      issue_type, object_part, severity
    """
    if not image_results:
        return _nei("No images available for review.", [], "unknown", "unknown", "unknown")

    # Pick best images: prefer those where claimed part and object are visible
    relevant = [r for r in image_results if r.get("claimed_part_visible") and r.get("claimed_object_visible")]
    object_visible = [r for r in image_results if r.get("claimed_object_visible")]
    any_visible = relevant or object_visible or image_results

    # If no relevant part visible at all
    if not relevant and not evidence_standard_met:
        return _nei(
            f"The {claimed_part} is not visible in any submitted image.",
            [],
            claimed_issue,
            claimed_part,
            "unknown",
        )

    # Work from best evidence image
    eval_images = relevant if relevant else any_visible
    best = _pick_best_image(eval_images)

    visible_issue = best.get("issue_type", "unknown")
    visible_part = best.get("object_part", "unknown") or claimed_part
    visible_severity = best.get("severity", "unknown")
    damage_visible = best.get("damage_visible", False)
    img_id = best.get("image_id", "img_1")

    # Collect supporting image IDs (all relevant images with damage)
    supporting = [
        r["image_id"] for r in image_results
        if r.get("damage_visible") and r.get("claimed_part_visible")
    ]

    # --- Decision rules ---

    # No damage visible but part is visible → contradicted if claim asserts damage
    if not damage_visible and relevant:
        claimed_damage_issues = {
            "dent", "scratch", "crack", "glass_shatter", "broken_part",
            "missing_part", "torn_packaging", "crushed_packaging", "water_damage", "stain"
        }
        if claimed_issue in claimed_damage_issues:
            return {
                "claim_status": "contradicted",
                "claim_status_justification": (
                    f"The {claimed_part} area is visible in {img_id}, but no {claimed_issue} is present."
                ),
                "supporting_image_ids": "none",
                "issue_type": claimed_issue,
                "object_part": claimed_part,
                "severity": "none",
            }

    # Issue type matches claim → supported
    if _issues_match(claimed_issue, visible_issue):
        return {
            "claim_status": "supported",
            "claim_status_justification": (
                f"{img_id} shows {visible_issue} on the {visible_part}, supporting the claim."
            ),
            "supporting_image_ids": ";".join(supporting) if supporting else img_id,
            "issue_type": visible_issue,
            "object_part": visible_part or claimed_part,
            "severity": visible_severity,
        }

    # Damage exists but doesn't match claim → contradicted
    if damage_visible and visible_issue not in ("unknown", "none"):
        return {
            "claim_status": "contradicted",
            "claim_status_justification": (
                f"Image shows {visible_issue} on {visible_part}, not the claimed {claimed_issue}."
            ),
            "supporting_image_ids": img_id,
            "issue_type": visible_issue,
            "object_part": visible_part or claimed_part,
            "severity": visible_severity,
        }

    # Cannot determine from evidence
    return _nei(
        f"Image evidence is insufficient to confirm or deny the {claimed_issue} on {claimed_part}.",
        [],
        visible_issue,
        visible_part or claimed_part,
        visible_severity,
    )


def _issues_match(claimed: str, visible: str) -> bool:
    """Flexible matching: treat semantically similar issues as matching."""
    if not claimed or not visible:
        return False
    if claimed == visible:
        return True
    aliases = {
        "crack": {"crack", "glass_shatter"},
        "glass_shatter": {"crack", "glass_shatter"},
        "broken_part": {"broken_part", "crack"},
        "torn_packaging": {"torn_packaging"},
        "crushed_packaging": {"crushed_packaging", "dent"},
        "water_damage": {"water_damage", "stain"},
        "stain": {"stain", "water_damage"},
    }
    return visible in aliases.get(claimed, {claimed})


def _pick_best_image(images: list[dict]) -> dict:
    """Return the highest quality, most informative image."""
    quality_rank = {"good": 3, "blurry": 2, "low_light": 1, "obstructed": 0, "cropped": 0}
    return max(images, key=lambda r: (
        quality_rank.get(r.get("image_quality", "good"), 0),
        int(r.get("damage_visible", False)),
        SEVERITY_ORDER.get(r.get("severity", "unknown"), -1)
    ))


def _nei(justification: str, supporting: list, issue: str, part: str, severity: str) -> dict:
    return {
        "claim_status": "not_enough_information",
        "claim_status_justification": justification,
        "supporting_image_ids": ";".join(supporting) if supporting else "none",
        "issue_type": issue,
        "object_part": part,
        "severity": severity,
    }
