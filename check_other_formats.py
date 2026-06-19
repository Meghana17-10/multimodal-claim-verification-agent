import sys
from pathlib import Path

test_dir = Path("dataset/images/test")
sample_dir = Path("dataset/images/sample")

for base in [test_dir, sample_dir]:
    for img in sorted(base.rglob("*")):
        if not img.is_file():
            continue
        d = img.read_bytes()
        if d[:2] == b'\xff\xd8':
            fmt = "JPEG"
        elif d[:8] == b'\x89PNG\r\n\x1a\n':
            fmt = "PNG"
        elif d[4:8] == b'ftyp':
            brand = d[8:12].decode(errors='replace')
            fmt = f"ISOBMFF/{brand}"
        elif d[:4] == b'RIFF':
            fmt = "RIFF/WEBP"
        else:
            fmt = f"UNKNOWN({d[:8].hex()})"
        
        # Only print non-JPEG, non-ISOBMFF/avif
        if fmt not in ("JPEG",) and "avif" not in fmt:
            sys.stdout.write(f"{img.relative_to(Path('dataset'))}: ext={img.suffix}  fmt={fmt}  size={img.stat().st_size}\n")
            sys.stdout.flush()
