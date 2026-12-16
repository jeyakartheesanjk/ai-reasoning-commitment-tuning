"""MINE. Human-readable summary of cold_start_lab.py's JSON. "Escaped" = mean test P(correct) reaches 1 %
(it starts at 1e-9). Usage: python lab_summary.py ../results/04_cold_start_lab.json"""
import json, sys
import numpy as np

THR = 0.01
d = json.load(open(sys.argv[1]))
runs, cfg = d["runs"], d["config"]
sel = lambda **kw: [r for r in runs if all(r[k] == v for k, v in kw.items())]
esc = lambda r: next((p["step"] for p in r["curve"] if p["test_p1"] >= THR), None)
last = lambda r: r["curve"][-1]
r0 = runs[0]
print(f"config: {cfg} · start P(correct) = 10^-{cfg['L']} · {r0['steps']} steps · M = {cfg['M']} traces/question")
print(f"total compute: {sum(r['seconds'] for r in runs):.0f} s over {len(runs)} runs\n")

print(f"A) cold start, clean labels, SGD lr {r0['lr']}: escape = test P(correct) >= {THR:g}")
print(f"   {'q':>5}  {'escaped':>8}  {'escape steps per seed':<24} {'final test P':>12} {'final greedy':>13}")
for q in sorted({r['q'] for r in sel(opt='sgd', noise=0.0)}):
    rs = sel(opt="sgd", noise=0.0, q=q)
    st = [esc(r) for r in rs]
    print(f"   {q:>5}  {sum(s is not None for s in st)}/{len(rs):<6}  {str(st):<24} "
          f"{np.mean([last(r)['test_p1'] for r in rs]):12.3g} {np.mean([last(r)['test_greedy'] for r in rs]):13.3f}")

print("\nB) 20 % label noise (another question's answer), test labels clean, mean over seeds")
print(f"   {'q':>5} {'greedy clean':>13} {'greedy noisy':>13} {'P(test) clean':>14} {'P(test) noisy':>14} "
      f"{'P(wrong lbl)':>13} {'P(true lbl)':>12}")
for q in sorted({r['q'] for r in sel(opt='sgd', noise=0.2)}):
    cl, nz = sel(opt="sgd", noise=0.0, q=q), sel(opt="sgd", noise=0.2, q=q)
    m = lambda rs, k: np.mean([last(r)[k] for r in rs])
    print(f"   {q:>5} {m(cl, 'test_greedy'):13.3f} {m(nz, 'test_greedy'):13.3f} {m(cl, 'test_p1'):14.4f} "
          f"{m(nz, 'test_p1'):14.4f} {np.mean([r['noisy_P_wrong_label'] for r in nz]):13.3g} "
          f"{np.mean([r['noisy_P_true_label'] for r in nz]):12.3g}")
print("   (P(wrong lbl) / P(true lbl): the probability the trained model gives the corrupted vs the true answer, on the "
      "noisy training questions)")

print("\nC) the same cold start with Adam (seed 0)")
for r in sorted(sel(opt="adam"), key=lambda r: r["q"]):
    print(f"   q={r['q']:<5} lr {r['lr']}: escape step {esc(r)}, final test P {last(r)['test_p1']:.3g}, "
          f"greedy {last(r)['test_greedy']:.3f}")

# D) follow-up (cold_start_lab.py --adam-noise): the noise test under Adam, seed 0
import os
fu = os.path.join(os.path.dirname(sys.argv[1]), "04b_adam_noise.json")
if os.path.exists(fu):
    print("\nD) 20 % label noise under Adam (seed 0), greedy exact match on the clean test set")
    for r in sorted(json.load(open(fu))["runs"], key=lambda r: r["q"]):
        clean = [c for c in sel(opt="adam") if c["q"] == r["q"]][0]
        print(f"   q={r['q']:<5} clean {last(clean)['test_greedy']:.3f} -> noisy {last(r)['test_greedy']:.3f}   "
              f"(P(wrong lbl) {r['noisy_P_wrong_label']:.3g}, P(true lbl) {r['noisy_P_true_label']:.3g})")
