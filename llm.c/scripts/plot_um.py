"""Step-latency figure for the Unified Memory experiments (standard library only).

Run from llm.c/:  python3 scripts/plot_um.py results_feiyu_um/bench_t4.csv results_feiyu_um/first_step.svg
Means of the 3 runs per mode: batch 4 from the 2_warm session, batch 8 from 1_cold_start.
"""
import csv
import sys
from collections import defaultdict
from statistics import mean

SESSIONS = {"4": "2_warm", "8": "1_cold_start"}
MODES = ["explicit", "um", "um_advise", "um_prefetch"]
FIRST, STEADY = "#f47230", "#257de0"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
W, H, TOP, BOTTOM = 660, 290, 62, 246
Y_MAX = 3500

runs = defaultdict(list)
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        if r["status"] == "ok" and SESSIONS.get(r["batch"]) == r["session"]:
            runs[r["batch"], r["mode"]].append((float(r["first_step_ms"]), float(r["mean_ms_without_first"])))

svg = []


def text(x, y, s, size=12, color=INK, anchor="middle", weight="normal"):
    svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" '
               f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{s}</text>')


def y_of(v):
    return BOTTOM - (BOTTOM - TOP) * v / Y_MAX


def bar(x, v, w, color):
    y, r = y_of(v), 3
    svg.append(f'<path d="M{x},{BOTTOM} V{y + r:.1f} Q{x},{y:.1f} {x + r},{y:.1f} H{x + w - r} '
               f'Q{x + w},{y:.1f} {x + w},{y + r:.1f} V{BOTTOM} Z" fill="{color}"/>')


svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
svg.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
for x, color, name in ((52, FIRST, "First step"), (142, STEADY, "Later steps (average)")):
    svg.append(f'<rect x="{x}" y="9" width="11" height="11" rx="2" fill="{color}"/>')
    text(x + 17, 19, name, anchor="start")
text(W - 8, 19, "Step latency in ms, mean of 3 runs", color=MUTED, anchor="end")

for left, right, batch in ((52, 344, "4"), (364, 656, "8")):
    text((left + right) / 2, 46, f"Batch size {batch}", size=13, weight="bold")
    for tick in range(0, Y_MAX + 1, 1000):
        svg.append(f'<line x1="{left}" x2="{right}" y1="{y_of(tick):.1f}" y2="{y_of(tick):.1f}" stroke="{GRID}"/>')
        if batch == "4":
            text(left - 6, y_of(tick) + 4, f"{tick:,}", size=11, color=MUTED, anchor="end")
    band = (right - left) / len(MODES)
    for i, mode in enumerate(MODES):
        values = runs[batch, mode]
        assert len(values) == 3, (batch, mode, len(values))
        first, steady = mean(v[0] for v in values), mean(v[1] for v in values)
        center = left + band * (i + 0.5)
        bar(center - 23, first, 22, FIRST)
        bar(center + 1, steady, 22, STEADY)
        text(center - 12, y_of(first) - 5, f"{first:,.0f}", size=11)
        text(center, BOTTOM + 18, mode)
        print(batch, mode, round(first, 1), round(steady, 1))
svg.append("</svg>")
with open(sys.argv[2], "w") as f:
    f.write("\n".join(svg))
