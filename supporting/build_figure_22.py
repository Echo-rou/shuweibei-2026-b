# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded usage dates for this manuscript: November 20–21 and 24, 2026.
# Assistance scope: rendering Figure 22 from the replayed results in Section 26.
# Source: manuscript reference [2] and Appendix A (AI Tool Usage Record).

"""Render Figure 22 from the restricted benchmark and continuous lower bound."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def load(results, name):
    return json.loads((results / name).read_text(encoding="utf-8"))


def build(results, output):
    diagnostic = load(results, "q4_restricted_gap.json")
    certificate = load(results, "q4_certified_lower_bound.json")
    restricted = {row["idx"]: row for row in diagnostic["rows"]}
    rows = sorted(certificate["rows"], key=lambda r: (r["gap"], r["idx"]))
    x = list(range(1, len(rows)+1))
    online = [r["online"] for r in rows]
    lower = [r["lb"] for r in rows]
    benchmark = [restricted[r["idx"]]["lb"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.0, 2.75))
    ax.fill_between(x, lower, online, color="#deebe8", label="Upper bound on possible gain")
    ax.plot(x, online, color="#284d75", linewidth=1.6, label="Online rescheduling")
    ax.plot(x, lower, color="#14705f", linewidth=1.4, label="Continuous lower bound")
    ax.plot(x, benchmark, color="#94533f", linewidth=1.1, linestyle="--",
            label="Restricted-search benchmark")
    ax.set(xlim=(1,len(x)), xlabel="Scenario ordered by certified gap", ylabel="Latest start (s)")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", alpha=.15)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), fontsize=7, ncol=2, frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=330, bbox_inches="tight", pad_inches=.075)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "reproduced")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "figure_22.png")
    args = parser.parse_args()
    build(args.results, args.output)

