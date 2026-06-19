"""
utils.py - Shared helpers: CSV loading, output normalization, logging setup.
"""

import logging
import os
import sys
from pathlib import Path

import pandas as pd


OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part",
    "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity",
]

VALID_ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown",
}

VALID_SEVERITIES = {"none", "low", "medium", "high", "unknown"}
VALID_STATUSES = {"supported", "contradicted", "not_enough_information"}


def setup_logging(level=logging.INFO):
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=level,
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def load_user_history(path: str) -> dict:
    """Return dict keyed by user_id for O(1) lookup."""
    df = load_csv(path)
    return df.set_index("user_id").to_dict(orient="index")


def load_evidence_requirements(path: str) -> list[dict]:
    df = load_csv(path)
    return df.to_dict(orient="records")


def parse_image_paths(raw: str) -> list[str]:
    return [p.strip() for p in raw.split(";") if p.strip()]


def normalize_output(row: dict) -> dict:
    """Clamp all output fields to allowed values."""
    row["issue_type"] = row.get("issue_type", "unknown") if row.get("issue_type") in VALID_ISSUE_TYPES else "unknown"
    row["severity"] = row.get("severity", "unknown") if row.get("severity") in VALID_SEVERITIES else "unknown"
    row["claim_status"] = row.get("claim_status", "not_enough_information") if row.get("claim_status") in VALID_STATUSES else "not_enough_information"
    row["evidence_standard_met"] = str(row.get("evidence_standard_met", False)).lower()
    row["valid_image"] = str(row.get("valid_image", False)).lower()
    return row


def resolve_image_path(raw_path: str, dataset_root: str) -> str:
    """Resolve image path relative to dataset root."""
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return str(p)
    candidate = Path(dataset_root) / p
    if candidate.exists():
        return str(candidate)
    return raw_path


def get_gemini_model(model_name: str = None):
    import base64, io
    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key:
        from groq import Groq
        client = Groq(api_key=groq_key)
        return _GroqModel(client, model_name or os.environ.get("GEMINI_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"))
    from google import genai
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("Set GROQ_API_KEY or GEMINI_API_KEY.")
    model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    if api_key.startswith("AQ."):
        import google.oauth2.credentials
        credentials = google.oauth2.credentials.Credentials(token=api_key)
        client = genai.Client(credentials=credentials, http_options={"api_version": "v1"})
    else:
        client = genai.Client(api_key=api_key)
    return _GeminiModel(client, model_name)


class _GroqModel:
    """Groq vision backend — drop-in replacement for _GeminiModel."""

    def __init__(self, client, model_name: str):
        self._client = client
        self._model = model_name

    def generate_content(self, parts):
        import io, base64
        from PIL import Image as _PIL
        content = []
        for part in parts:
            if isinstance(part, str):
                content.append({"type": "text", "text": part})
            else:
                # Get raw bytes regardless of type
                if hasattr(part, "mime"):  # _RawImage
                    raw = part._data
                else:  # PIL Image
                    buf = io.BytesIO()
                    img = part
                    if img.mode not in ("RGB", "L"):
                        img = img.convert("RGB")
                    img.save(buf, format="JPEG", quality=85)
                    raw = buf.getvalue()
                # Always re-encode as JPEG at 512px via PIL to ensure compatibility
                try:
                    img = _PIL.open(io.BytesIO(raw))
                    img.thumbnail((512, 512))
                    buf = io.BytesIO()
                    img.convert("RGB").save(buf, format="JPEG", quality=75)
                    jpeg_bytes = buf.getvalue()
                except Exception:
                    # PIL can't decode (e.g. AVIF without plugin) — send raw but capped at 1MB
                    jpeg_bytes = raw[:1_000_000]
                b64 = base64.b64encode(jpeg_bytes).decode()
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": content}],
            temperature=0,
            max_tokens=2048,
        )
        return _GroqResponse(response.choices[0].message.content)


class _GroqResponse:
    def __init__(self, text: str):
        self.text = text


class _GeminiModel:
    """Thin wrapper so all call sites use model.generate_content([prompt, img]) unchanged."""

    def __init__(self, client, model_name: str):
        from google.genai import types as _types
        self._client = client
        self._model = model_name
        self._types = _types

    def generate_content(self, parts):
        """Accept list of [str] or [str, PIL.Image | _RawImage]."""
        import io
        contents = []
        for part in parts:
            if isinstance(part, str):
                contents.append(part)
            elif hasattr(part, "mime"):  # _RawImage with raw bytes
                buf = io.BytesIO()
                part.save(buf)
                contents.append(
                    self._types.Part.from_bytes(data=buf.getvalue(), mime_type=part.mime)
                )
            else:
                # Standard PIL Image
                buf = io.BytesIO()
                image = part
                if image.mode not in ("RGB", "L"):
                    image = image.convert("RGB")
                image.save(buf, format="JPEG")
                contents.append(
                    self._types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")
                )
        return self._client.models.generate_content(
            model=self._model,
            contents=contents,
        )
