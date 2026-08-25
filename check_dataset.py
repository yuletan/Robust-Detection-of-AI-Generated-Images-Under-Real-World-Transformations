import argparse
import io
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

LABEL_CANDIDATES = ["label", "labels", "class", "target", "category", "y"]
IMAGE_NAME_HINTS = ["image", "img", "photo", "picture", "jpg", "jpeg", "png"]


def detect_columns(schema, image_col_arg, label_col_arg):
    fields = {f.name: str(f.type) for f in schema}

    image_col = image_col_arg
    if image_col is None:
        for name, t in fields.items():
            if "struct" in t.lower() and ("bytes" in t.lower() or "path" in t.lower()):
                image_col = name
                break
        if image_col is None:
            hinted = [n for n in fields if any(h in n.lower() for h in IMAGE_NAME_HINTS)]
            binary_hinted = [n for n in hinted if "binary" in fields[n].lower()]
            if binary_hinted:
                image_col = binary_hinted[0]
            elif hinted:
                image_col = hinted[0]
            else:
                binaries = [n for n, t in fields.items() if "binary" in t.lower()]
                if len(binaries) == 1:
                    image_col = binaries[0]
    if image_col is None:
        return None, None, f"No image column detected. Columns: {fields}"

    label_col = label_col_arg
    if label_col is None:
        for cand in LABEL_CANDIDATES:
            if cand in fields and cand != image_col:
                label_col = cand
                break
        if label_col is None:
            others = [n for n in fields if n != image_col]
            if len(others) == 1:
                label_col = others[0]
    if label_col is None:
        return None, None, f"No label column detected. Columns: {fields}"

    return image_col, label_col, None


def check_files(paths, image_col_arg=None, label_col_arg=None, decode_samples=8):
    problems = []
    warnings = []
    all_label_values = []

    for path in paths:
        pf = pq.ParquetFile(path)
        image_col, label_col, err = detect_columns(pf.schema_arrow, image_col_arg, label_col_arg)
        if err:
            problems.append(f"{path.name}: {err}")
            continue

        print(f"\n=== {path.name} ===")
        print(f"rows: {pf.metadata.num_rows} | row groups: {pf.metadata.num_row_groups}")
        print(f"columns: {[f.name for f in pf.schema_arrow]}")
        print(f"image column: '{image_col}' | label column: '{label_col}'")

        labels = pf.read(columns=[label_col]).column(0).to_pylist()
        all_label_values.extend(labels)

        decoded_ok = 0
        decoded_fail = 0
        checked = 0
        for batch in pf.iter_batches(batch_size=64, columns=[image_col]):
            col = batch.column(0).to_pylist()
            for val in col:
                if checked >= decode_samples:
                    break
                checked += 1
                raw = val.get("bytes") if isinstance(val, dict) else val
                try:
                    img = Image.open(io.BytesIO(raw))
                    img.verify()
                    decoded_ok += 1
                except Exception:
                    decoded_fail += 1
            if checked >= decode_samples:
                break
        print(f"decode check: {decoded_ok}/{checked} sample images opened OK")
        if decoded_fail and not decoded_ok:
            problems.append(f"{path.name}: none of the {checked} sampled images could be decoded")
        elif decoded_fail:
            warnings.append(f"{path.name}: {decoded_fail}/{checked} sampled images failed to decode")

    if not all_label_values:
        return problems, warnings

    classes = Counter(all_label_values)
    counts = sorted(classes.values())
    total = sum(counts)
    print(f"\n=== labels ({len(classes)} classes) ===")
    shown = list(classes.items())
    if len(shown) > 20:
        print(f"(showing first 20 of {len(shown)})")
    for k, v in shown[:20]:
        print(f"  {k!r}: {v}")

    smallest = counts[0]
    largest = counts[-1]
    if total < 100:
        warnings.append(f"only {total} rows total - very small dataset")
    if smallest < 20:
        warnings.append(f"smallest class has only {smallest} images (recommend 20+ each)")
    if largest / max(smallest, 1) > 10:
        warnings.append(f"class imbalance: largest class has {largest}, smallest has {smallest} (>10x)")

    return problems, warnings


def main():
    ap = argparse.ArgumentParser(description="Validate parquet dataset before Colab training")
    ap.add_argument("files", nargs="+", help="parquet file(s), wildcards OK")
    ap.add_argument("--image-col", default=None, help="force image column name")
    ap.add_argument("--label-col", default=None, help="force label column name")
    args = ap.parse_args()

    paths = []
    for pattern in args.files:
        p = Path(pattern)
        if any(ch in pattern for ch in "*?["):
            base = p.parent if str(p.parent) else Path()
            matches = sorted(base.glob(p.name))
            paths.extend(matches)
        else:
            paths.append(p)

    missing = [p for p in paths if not p.exists()]
    for p in missing:
        problems_missing = True
        print(f"MISSING: {p}")
    if missing:
        sys.exit(2)

    problems, warnings = check_files(paths, args.image_col, args.label_col)

    print("\n" + "=" * 50)
    for w in warnings:
        print(f"WARN: {w}")
    for p in problems:
        print(f"FAIL: {p}")

    if problems:
        print("\nNOT READY - fix the failures above.")
        sys.exit(1)
    if warnings:
        print("\nREADY (with warnings above - training will work, results may suffer)")
    else:
        print("\nREADY - drop this file in MyDrive and run the Colab notebook.")


if __name__ == "__main__":
    main()
