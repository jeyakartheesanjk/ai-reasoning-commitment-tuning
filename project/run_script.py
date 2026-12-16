"""Runs the script's commitment_tuning.py unchanged (headless): plt.show() saves the chart instead of opening a
window. With a noise argument it swaps the line `noise_ratio = 0.20` the way the script's Step 9 says to.
Usage: python run_script.py OUT.png [NOISE]"""
import io, sys, contextlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
src = (Path(__file__).parent / "commitment_tuning.py").read_text()
if len(sys.argv) > 2:
    assert src.count("noise_ratio = 0.20\n") == 1
    src = src.replace("noise_ratio = 0.20\n", f"noise_ratio = {sys.argv[2]}\n")
plt.show = lambda *a, **k: plt.savefig(out, dpi=120)
exec(compile(src, "commitment_tuning.py", "exec"), {"__name__": "__main__"})
