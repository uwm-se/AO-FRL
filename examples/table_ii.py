"""Compare published Table II entries or draw the README figure. No training."""
import argparse
import csv
from decimal import Decimal
from html import escape
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
CHART = DOCS / "assets" / "table-ii.svg"
METRICS = (
    ("Accuracy", "best_accuracy_pct", "accuracy_round"),
    ("Macro-F1", "best_macro_f1_pct", "f1_round"),
)


def label(row):
    if row["sigma"]:
        return f'AO-FRL  σ = {row["sigma"]}'
    if row["fedprox_mu"]:
        return f'FedProx  μ = {row["fedprox_mu"]}'
    return row["method"]


def compare(ao, reference):
    print("CIFAR-100 | Table II | published peaks")
    print(f"{label(ao)} vs {label(reference)}")
    for name, score, rnd in METRICS:
        gap = Decimal(ao[score]) - Decimal(reference[score])
        print(f"{name}: {ao[score]}% (round {ao[rnd]}) vs "
              f"{reference[score]}% (round {reference[rnd]})  {gap:+f} pp")
    print("pp = percentage points. Each metric uses its own best round.")
    print("Equal-budget comparisons require per-round logs.")


def figure(rows):
    """Two dot plots with the same axis. Preserve the paper's printed precision."""
    ink, muted, teal, blue = "#10263c", "#435c72", "#00796d", "#3b6397"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="536" '
        'viewBox="0 0 960 536" role="img" aria-labelledby="title desc">',
        '<title id="title">Peak accuracy and macro-F1 on CIFAR-100</title>',
        '<desc id="desc">Eight settings from Table II. Each dot marks one '
        'published peak. Both axes run from 56 to 68 percent.</desc>',
        '<rect width="960" height="536" fill="#f6f9fc" rx="16"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, value, size=20, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')

    text(26, 40, "Peak scores on CIFAR-100", 29, weight=700)
    text(934, 39, "AO-FRL   /   IEEE COMPSAC 2026", 18, teal, 700, "end")
    text(26, 72, "Table II    ·    20 clients    ·    Dirichlet α = 0.3    ·    Up to 80 rounds", 19, muted)
    text(26, 115, "Setting", 20, weight=700)
    for i in range(len(rows)):
        if i % 2 == 1:
            svg.append(f'<rect x="12" y="{154 + 40*i}" width="936" height="40" '
                       'rx="5" fill="#e9f0f6"/>')
    for left, (name, score, _) in zip((248, 608), METRICS):
        text(left, 115, name + " (%)", 20, weight=700)
        for tick in range(56, 69, 4):
            x = left + (tick - 56) * 18
            text(x, 144, str(tick), 17, muted, anchor="middle")
            svg.append(f'<path d="M{x} 154v320" stroke="#b8c9d7" stroke-dasharray="3 4"/>')
        for i, row in enumerate(rows):
            y = 174 + 40*i
            color = teal if row["method"] == "AO-FRL" else blue
            if left == 248:
                text(26, y + 7, label(row), 20, color, 700)
            value = Decimal(row[score])
            if not 56 <= value <= 68:
                raise ValueError("Revisit the axis limits for these scores")
            x = left + (value - 56) * 18
            svg.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{color}"/>')
            text(left + 322, y + 7, row[score], 21, ink, 700, "end")
    text(26, 502, "Each metric uses its own best round. The peaks can occur at different rounds.", 18, muted)
    text(26, 525, "Lei Yao  ·  Tian Zhao", 16, muted)
    text(934, 525, "doi.org/10.1109/COMPSAC69091.2026.00016", 16, muted, anchor="end")
    return "\n".join(svg + ["</g>", "</svg>", ""])


def main():
    with (DOCS / "table-ii.csv").open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    ao = {r["sigma"]: r for r in rows if r["method"] == "AO-FRL"}
    refs = {r["method"]: r for r in rows if r["method"] != "AO-FRL"}
    if len(rows) != 8 or len(ao) != 4 or len(refs) != 4:
        raise ValueError("Expected the eight distinct settings from Table II")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sigma", choices=ao, default="0.02")
    parser.add_argument("--baseline", choices=refs, default="FedAdam")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--svg", action="store_true", help="Print the full SVG to stdout")
    mode.add_argument("--check", action="store_true", help="Check the SVG against the CSV")
    args = parser.parse_args()
    if args.svg:
        print(figure(rows), end="")
    elif args.check:
        if CHART.read_text(encoding="utf-8") != figure(rows):
            parser.error("Table II figure differs from the CSV. Regenerate it with --svg.")
        print("PASS: Table II figure matches all 8 CSV rows.")
    else:
        compare(ao[args.sigma], refs[args.baseline])


if __name__ == "__main__":
    main()
