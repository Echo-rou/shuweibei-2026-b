# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded usage dates for this manuscript: November 20–21 and 24, 2026.
# Assistance scope: organizing the extended-analysis reproduction commands in Section 27.
# Source: manuscript reference [2] and Appendix A (AI Tool Usage Record).

"""Run the added analyses using the frozen inputs in this archive."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
JOBS = (
    ("validate_release.py",),
    ("continuous_study.py",),
    ("continuous_refine.py",),
    ("continuous_verify.py",),
    ("continuous_multi_structure.py",),
    ("sensitivity_true.py",),
    ("q4_random_stats.py", "120", "20261124"),
    ("q4_random_stats.py", "30", "20261123"),
    ("q4_restricted_gap.py", "30", "20261123"),
    ("q4_lower_bound.py",),
    ("build_figure_22.py",),
    ("verify_extended_results.py",),
)

if __name__ == "__main__":
    for script, *arguments in JOBS:
        print(f"\n{script} {' '.join(arguments)}", flush=True)
        command = [sys.executable, "-X", "utf8", "-X", "faulthandler", str(ROOT / script), *arguments]
        result = subprocess.run(command, cwd=ROOT)
        if sys.platform == "win32" and result.returncode & 0xffffffff == 0xc0000005:
            print("Windows reported a native access violation. Retrying this step once.", flush=True)
            result = subprocess.run(command, cwd=ROOT)
        result.check_returncode()

