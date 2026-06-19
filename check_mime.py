import sys
from pathlib import Path

sys.path.insert(0, "code")

# 1. Show what mime _RawImage assigns to each file
print("=== _RawImage MIME assignment ===")
for name in ["img_1.jpg", "img_2.jpg", "img_3.jpg"]:
    p = Path("dataset/images/test/case_001") / name
    ext = p.suffix.lower()
    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".png": "image/png", ".webp": "image/webp",
                ".avif": "image/avif"}
    assigned_mime = mime_map.get(ext, "image/jpeg")
    d = p.read_bytes()
    brand = d[8:12].decode(errors='replace') if d[4:8] == b'ftyp' else "N/A"
    true_fmt = f"ISOBMFF/avif" if brand == "avif" else ("JPEG" if d[:2] == b'\xff\xd8' else "other")
    sys.stdout.write(
        f"{name}: ext={ext!r}  assigned_mime={assigned_mime!r}  true_format={true_fmt}\n"
        f"  MISMATCH={assigned_mime != 'image/avif' and true_fmt == 'ISOBMFF/avif'}\n"
    )
    sys.stdout.flush()

# 2. Count how many test images are AVIF masquerading as .jpg
print("\n=== AVIF-as-JPG across full test set ===")
test_dir = Path("dataset/images/test")
total, avif_as_jpg, pure_jpg = 0, 0, 0
for img in sorted(test_dir.rglob("*.jpg")):
    d = img.read_bytes()
    total += 1
    if d[4:8] == b'ftyp':
        avif_as_jpg += 1
    elif d[:2] == b'\xff\xd8':
        pure_jpg += 1

sys.stdout.write(f"Total .jpg files : {total}\n")
sys.stdout.write(f"  True JPEG      : {pure_jpg}\n")
sys.stdout.write(f"  AVIF as .jpg   : {avif_as_jpg}\n")
sys.stdout.write(f"  Other          : {total - pure_jpg - avif_as_jpg}\n")
sys.stdout.flush()

# 3. Does google-genai accept image/avif?
print("\n=== Gemini Part.from_bytes with image/avif ===")
try:
    from google.genai import types
    data = Path("dataset/images/test/case_001/img_1.jpg").read_bytes()
    # Try with wrong mime (image/jpeg for an avif file)
    part_wrong = types.Part.from_bytes(data=data, mime_type="image/jpeg")
    sys.stdout.write(f"Part created with image/jpeg (wrong): OK — object type={type(part_wrong)}\n")
    # Try with correct mime
    part_correct = types.Part.from_bytes(data=data, mime_type="image/avif")
    sys.stdout.write(f"Part created with image/avif (correct): OK — object type={type(part_correct)}\n")
    sys.stdout.flush()
except Exception as e:
    sys.stdout.write(f"Part.from_bytes failed: {type(e).__name__}: {e}\n")
    sys.stdout.flush()
