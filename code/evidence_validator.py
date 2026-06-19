"""
evidence_validator.py - Validate whether submitted images meet evidence requirements.
"""

import logging

logger = logging.getLogger(__name__)


def validate_evidence(
    claim_object: str,
    claimed_part: str,
    claimed_issue: str,
    image_results: list[dict],
    evidence_requirements: list[dict],
) -> tuple[bool, str]:
    """
    Check if at least one image satisfies evidence requirements for this claim.
    Returns (evidence_standard_met: bool, reason: str)
    """
    if not image_results:
        return False, "No images submitted for review."

    # Check if any image shows the claimed object
    object_visible_in_any = any(r.get("claimed_object_visible", False) for r in image_results)
    if not object_visible_in_any:
        return False, f"No image shows the claimed {claim_object}."

    # Check if any image shows the claimed part
    part_visible_in_any = any(r.get("claimed_part_visible", False) for r in image_results)

    # Check image quality - at least one usable image needed
    usable_images = [r for r in image_results if r.get("image_quality") in ("good", "blurry")]
    if not usable_images:
        return False, "All submitted images are too obstructed or low quality to evaluate."

    # Load relevant evidence requirement text
    req_text = _get_requirement_text(claim_object, claimed_issue, evidence_requirements)

    if not part_visible_in_any:
        return False, f"The claimed part ({claimed_part}) is not clearly visible in any submitted image."

    if part_visible_in_any and usable_images:
        return True, _build_met_reason(image_results, claimed_part, req_text)

    return False, "Images do not sufficiently show the claimed part for evaluation."


def _get_requirement_text(claim_object: str, claimed_issue: str, requirements: list[dict]) -> str:
    """Find the most relevant evidence requirement description."""
    issue_lower = (claimed_issue or "").lower()
    for req in requirements:
        obj = req.get("claim_object", "").lower()
        applies = req.get("applies_to", "").lower()
        if obj not in ("all", claim_object.lower()):
            continue
        if any(kw in issue_lower for kw in applies.split(" or ")):
            return req.get("minimum_image_evidence", "")
    # Fall back to general requirement
    for req in requirements:
        if req.get("requirement_id") == "REQ_GENERAL_OBJECT_PART":
            return req.get("minimum_image_evidence", "")
    return ""


def _build_met_reason(image_results: list[dict], claimed_part: str, req_text: str) -> str:
    """Build a concise human-readable reason for evidence_standard_met=true."""
    good_imgs = [r for r in image_results if r.get("image_quality") == "good" and r.get("claimed_part_visible")]
    if good_imgs:
        img_id = good_imgs[0]["image_id"]
        return f"The {claimed_part} is visible and the image quality is sufficient ({img_id})."
    # Blurry but still visible
    blurry_visible = [r for r in image_results if r.get("claimed_part_visible")]
    if blurry_visible:
        return f"The {claimed_part} is visible in the submitted image(s), sufficient for evaluation."
    return "The submitted image set meets the minimum evidence standard."


def check_valid_image(image_results: list[dict]) -> bool:
    """Return True if the image set as a whole is usable for automated review."""
    return any(
        r.get("claimed_object_visible", False) and r.get("image_quality") in ("good", "blurry")
        for r in image_results
    )
