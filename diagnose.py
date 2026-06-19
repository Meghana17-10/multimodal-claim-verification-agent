"""
diagnose.py - Root-cause investigation for image path + Gemini delivery failure.
Run from project root:  python diagnose.py
"""

import io
import json
import os
import re
import sys
import time
from pathlib import Path

# ── 0. Environment ────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 0: ENVIRONMENT")
print("=" * 60)
print("cwd              :", Path(".").resolve())
print("script dir       :", Path(__file__).parent.resolve())
print("GEMINI_API_KEY   :", "SET" if os.environ.get("GEMINI_API_KEY") else "*** NOT SET ***")
print()

# ── 1. Path resolution ────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: PATH RESOLUTION (row 0)")
print("=" * 60)

import pandas as pd

DATASET_DIR = Path(__file__).parent / "dataset"
claims_csv = DATASET_DIR / "claims.csv"
print("DATASET_DIR      :", DATASET_DIR.resolve())
print("claims.csv exists:", claims_csv.exists())

df = pd.read_csv(claims_csv)
row = df.iloc[0].to_dict()
print("user_id          :", row["user_id"])
print("claim_object     :", row["claim_object"])
print("raw image_paths  :", row["image_paths"])
print()

raw_paths = [p.strip() for p in row["image_paths"].split(";") if p.strip()]

sys.path.insert(0, str(Path(__file__).parent / "code"))
from utils import resolve_image_path

resolved_paths = []
for raw_p in raw_paths:
    resolved = resolve_image_path(raw_p, str(DATASET_DIR))
    exists = Path(resolved).exists()
    print(f"  CSV path      : {raw_p!r}")
    print(f"  Resolved      : {resolved!r}")
    print(f"  path.exists() : {exists}")
    if not exists:
        # Show what candidate was tried
        candidate = DATASET_DIR / raw_p
        print(f"  Candidate tried: {candidate}  exists={candidate.exists()}")
    print()
    resolved_paths.append(resolved)

# ── 2. Image loading ──────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 2: IMAGE LOADING")
print("=" * 60)

from PIL import Image

def _load_image_diag(img_path: Path):
    print(f"  Loading: {img_path}")
    print(f"  Absolute: {img_path.resolve()}")
    print(f"  exists(): {img_path.exists()}")
    if not img_path.exists():
        print("  RESULT: None (file not found)")
        return None
    try:
        img = Image.open(img_path)
        img.verify()
        img = Image.open(img_path)
        print(f"  RESULT: PIL.Image  mode={img.mode}  size={img.size}")
        return img
    except Exception as e1:
        print(f"  PIL failed ({e1}), trying _RawImage...")
        try:
            data = img_path.read_bytes()
            ext = img_path.suffix.lower()
            mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                    ".png": "image/png", ".webp": "image/webp",
                    ".avif": "image/avif"}.get(ext, "image/jpeg")
            print(f"  RESULT: _RawImage  mime={mime}  bytes={len(data)}")
            return ("_RawImage", data, mime)
        except Exception as e2:
            print(f"  RESULT: None (both loaders failed: {e2})")
            return None

loaded = []
for rp in resolved_paths:
    img = _load_image_diag(Path(rp))
    loaded.append(img)
    print()

images_appended = sum(1 for x in loaded if x is not None)
print(f"Images successfully loaded : {images_appended} / {len(resolved_paths)}")
print()

# ── 3. Gemini parts assembly ──────────────────────────────────────────────────
print("=" * 60)
print("STEP 3: GEMINI PARTS ASSEMBLY")
print("=" * 60)

prompt_stub = f"[DIAGNOSTIC PROMPT] claim_object={row['claim_object']}"
parts = [prompt_stub]
for img in loaded:
    if img is not None:
        parts.append(img)

print(f"Total parts in list        : {len(parts)}")
print(f"  [0] type=str  len={len(parts[0])}")
for i, p in enumerate(parts[1:], 1):
    if isinstance(p, tuple):
        print(f"  [{i}] type=_RawImage  mime={p[2]}  bytes={len(p[1])}")
    else:
        print(f"  [{i}] type={type(p).__name__}  mode={getattr(p, 'mode', '?')}  size={getattr(p, 'size', '?')}")

print()
print(f"Total images appended to prompt: {len(parts) - 1}")
if len(parts) - 1 == 0:
    print("  *** CONFIRMED: 0 images reach Gemini — this is the root cause ***")
else:
    print("  Images ARE reaching the parts list correctly.")
print()

# ── 4. Gemini call (only if API key is set) ───────────────────────────────────
print("=" * 60)
print("STEP 4: LIVE GEMINI CALL")
print("=" * 60)

if not os.environ.get("GEMINI_API_KEY"):
    print("SKIPPED — GEMINI_API_KEY not set.")
    print()
else:
    try:
        from utils import get_gemini_model
        from image_analyzer import analyze_claim

        # Monkey-patch _fallback_result to detect silent failures
        import image_analyzer as _ia
        _orig_fallback = _ia._fallback_result
        _fallback_triggered = []

        def _patched_fallback(user_claim, image_paths):
            print("*** FALLBACK RESULT TRIGGERED ***")
            import traceback
            traceback.print_stack()
            _fallback_triggered.append(True)
            return _orig_fallback(user_claim, image_paths)

        _ia._fallback_result = _patched_fallback

        model = get_gemini_model()
        print("Model initialised OK")
        print("Calling analyze_claim for row 0...")
        print()

        t0 = time.time()
        result = analyze_claim(
            row["user_claim"],
            row["claim_object"],
            resolved_paths,
            model,
        )
        elapsed = time.time() - t0

        print()
        print(f"Elapsed: {elapsed:.1f}s")
        print("Fallback triggered:", bool(_fallback_triggered))
        print()
        print("=== GEMINI RESPONSE (full) ===")
        print(json.dumps(result, indent=2))

        # Summary
        print()
        print("=== DIAGNOSIS SUMMARY ===")
        imgs = result.get("images", [])
        print(f"Images in response        : {len(imgs)}")
        for img in imgs:
            print(f"  {img.get('image_id')}: claimed_object_visible={img.get('claimed_object_visible')}  "
                  f"claimed_part_visible={img.get('claimed_part_visible')}  "
                  f"damage_visible={img.get('damage_visible')}  "
                  f"issue_type={img.get('issue_type')}")

    except Exception as exc:
        print(f"EXCEPTION during Gemini call: {type(exc).__name__}: {exc}")
        import traceback
        traceback.print_exc()

print()
print("=" * 60)
print("DIAGNOSIS COMPLETE")
print("=" * 60)
