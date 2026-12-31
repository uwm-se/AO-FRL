"""Select the last logged checkpoint within a byte budget. No interpolation."""
import argparse
import csv
from io import StringIO
from pathlib import Path

FIELDS = ("round", "cumulative_comm_bytes", "accuracy", "macro_f1")
DEMO = {
    "synthetic-A": "1,300000,0.61,0.60\n2,700000,0.64,0.62\n3,1100000,0.67,0.64",
    "synthetic-B": "1,600000,0.62,0.59\n2,1200000,0.65,0.63",
}


def select(stream, cap):
    """Return (round, bytes, accuracy, macro F1), or None if no row fits."""
    rows = csv.DictReader(stream)
    fields = rows.fieldnames or []
    if len(fields) != len(set(fields)) or not set(FIELDS).issubset(fields):
        raise ValueError("Expected unique headers including " + ", ".join(FIELDS))
    prev_round, prev_bytes = -1, 0
    chosen = None
    for row in rows:
        try:
            rnd = int(row["round"])
            size = int(row["cumulative_comm_bytes"])
            acc, f1 = float(row["accuracy"]), float(row["macro_f1"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Bad number at line {rows.line_num}") from exc
        if (None in row or rnd <= prev_round or size < prev_bytes
                or not 0 <= acc <= 1 or not 0 <= f1 <= 1):
            raise ValueError(f"Invalid row or log ordering at line {rows.line_num}")
        prev_round, prev_bytes = rnd, size
        if size <= cap:
            chosen = rnd, size, acc, f1
    if prev_round < 0:
        raise ValueError("No data rows")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-bytes", type=int, default=1000000)
    parser.add_argument("logs", nargs="*", type=Path, help="Per-round CSV files")
    args = parser.parse_args()
    if args.budget_bytes < 0:
        parser.error("The budget must be nonnegative")
    if not args.logs:
        print("Synthetic example only. No paper results or measurements.")
    print(f"Last logged checkpoint at or below {args.budget_bytes:,} bytes")
    for key in args.logs or DEMO:
        try:
            if args.logs:
                with key.open(encoding="utf-8-sig", newline="") as stream:
                    row = select(stream, args.budget_bytes)
            else:
                row = select(StringIO(",".join(FIELDS) + "\n" + DEMO[key]), args.budget_bytes)
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(f"{key} - {exc}")
        if row is None:
            print(key, "— no checkpoint fits")
            continue
        rnd, size, acc, f1 = row
        print(f"{key}  round {rnd}  {size:,} bytes  accuracy {acc:.2%}  macro F1 {f1:.2%}")


if __name__ == "__main__":
    main()
