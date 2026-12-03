"""Tiny CSV helpers built on the Python standard library (no pandas).

Data are kept as a dict of columns: {column name: list of values or numpy array}.
"""
import csv
import sys

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def read_csv(path):
    """Read a CSV file into {lower-cased column name: list of strings}."""
    for enc in ("utf-8-sig", "latin-1"):
        try:
            with open(path, newline="", encoding=enc) as f:
                reader = csv.reader(f)
                header = [h.strip().lower() for h in next(reader)]
                cols = {h: [] for h in header}
                for row in reader:
                    if not row:
                        continue
                    row = row + [""] * (len(header) - len(row))
                    for h, v in zip(header, row):
                        cols[h].append(v)
            return cols
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {path}")


def _fmt(v):
    if hasattr(v, "item"):          # numpy scalar -> python scalar
        v = v.item()
    if isinstance(v, float):
        return repr(v)                # full precision: the CSV round-trips exactly
    return v


def write_csv(path, columns):
    """Write {column name: sequence} to a CSV file (all sequences must have equal length)."""
    names = list(columns)
    n = len(columns[names[0]])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(names)
        for i in range(n):
            w.writerow([_fmt(columns[c][i]) for c in names])
