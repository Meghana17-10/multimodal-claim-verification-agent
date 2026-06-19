from pathlib import Path
import sys

base = Path("dataset/images/test/case_001")
for name in ["img_1.jpg", "img_2.jpg", "img_3.jpg"]:
    p = base / name
    d = p.read_bytes()
    header = d[:16].hex()
    if d[:2] == b'\xff\xd8':
        fmt = "JPEG"
    elif d[:8] == b'\x89PNG\r\n\x1a\n':
        fmt = "PNG"
    elif d[4:8] == b'ftyp':
        brand = d[8:12].decode(errors='replace')
        fmt = f"ISOBMFF/brand={brand}"
    else:
        fmt = "UNKNOWN"
    sys.stdout.write(f"{name}: fmt={fmt}  size={p.stat().st_size}  header={header}\n")
    sys.stdout.flush()

# Also sample a few more cases
sys.stdout.write("\n--- Broader sample ---\n")
for case in ["case_003", "case_004", "case_005"]:
    folder = Path("dataset/images/test") / case
    if folder.exists():
        for f in sorted(folder.iterdir())[:2]:
            d = f.read_bytes()
            if d[:2] == b'\xff\xd8':
                fmt = "JPEG"
            elif d[:8] == b'\x89PNG\r\n\x1a\n':
                fmt = "PNG"
            elif d[4:8] == b'ftyp':
                brand = d[8:12].decode(errors='replace')
                fmt = f"ISOBMFF/brand={brand}"
            else:
                fmt = "UNKNOWN"
            sys.stdout.write(f"{case}/{f.name}: fmt={fmt}\n")
            sys.stdout.flush()
