# Commitment tuning: the script's experiment, the checks, and a cold-start lab

| file | what |
|---|---|
| `commitment_tuning.py` | **SCRIPT.** Steps 2–8 of the script's section 7, assembled in order, unchanged |
| `run_script.py` | runs `commitment_tuning.py` headless (`plt.show()` saves the chart). With a noise argument it swaps `noise_ratio = 0.20` exactly as the script's Step 9 says |
| `math_check.py` | **MINE.** The script's amplification numbers, plus a finite-difference check of the update against the paper's loss `l_q = (1 - P^(1-q))/(1-q)`. The script's update at q follows the loss at q + 1 |
| `toy_seeds.py` | **MINE.** The script's toy and **FIX 1** (`target_probability ** (1 - q)`): 20 seeds, a 1,000-point clean test set, noise of 0/5/20/40 % |
| `cold_start_lab.py` | **MINE.** A NumPy toy with a real cold start: a latent rule (the "trace"), a 9-digit exact-match answer (P = 10⁻⁹ at the start), and the paper's GARL estimator (M sampled traces, teacher-forced answer likelihood, `mean(w·grad) / mean(w)^q`). Plus 20 % label noise as in the paper's Sec. 5.3 and an Adam check |
| `lab_summary.py` | a readable summary of the lab's JSON |
| `run_all.sh` | re-runs everything into `../results` (about 25 min; the lab is most of it) |

## Run

```bash
uv venv .venv && uv pip install numpy matplotlib      # the script says: pip install numpy matplotlib
.venv/bin/python run_script.py chart.png              # the script's experiment (noise 0.20)
.venv/bin/python run_script.py chart.png 0.40         # Step 9
./run_all.sh                                          # everything
```

The lab is a teaching toy. It is not Google's code and not a language model, and its q threshold depends on its
learning rate and step budget. It shows the paper's mechanism, not the paper's numbers.
