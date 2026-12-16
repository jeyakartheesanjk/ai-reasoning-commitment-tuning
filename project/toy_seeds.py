"""MINE. The script's toy, measured more carefully (the script's own Step 9 advice): 20 seeds, a separate clean test
set of 1,000 points, noise 0/5/20/40 %. Compares the script's update (weight P**-q on the log-loss gradient) with
FIX 1 (weight P**(1-q), the paper's J_Q gradient). Everything else is the script's train_model: zero init, 100 epochs,
lr 0.05, probability clip 0.05, gradient clip +-5."""
import json, sys
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def train(X, y, q, power, epochs=100, lr=0.05):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        tp = np.clip(np.where(y == 1, p, 1 - p), 0.05, 1.0)
        amp = tp ** power(q)
        err = p - y
        gw = np.clip(((amp * err)[:, None] * X).mean(axis=0), -5, 5)
        gb = np.clip(np.mean(amp * err), -5, 5)
        w -= lr * gw
        b -= lr * gb
    return w, b


def data(rng, n):
    X = rng.standard_normal((n, 2))
    return X, ((X[:, 0] + X[:, 1]) > 0).astype(int)


VARIANTS = {"script": lambda q: -q, "fix": lambda q: 1 - q}
QS, NOISES, SEEDS = [0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.05, 0.20, 0.40], range(20)
out = {}
for noise in NOISES:
    for name, power in VARIANTS.items():
        for q in QS:
            accs = []
            for s in SEEDS:
                rng = np.random.default_rng(s)
                X, y = data(rng, 1000)
                Xt, yt = data(rng, 1000)
                yn = y.copy()
                idx = rng.choice(len(y), int(len(y) * noise), replace=False)
                yn[idx] = 1 - yn[idx]
                w, b = train(X, yn, q, power)
                accs.append(float(np.mean((sigmoid(Xt @ w + b) >= 0.5) == yt)))
            out[f"{noise}|{name}|{q}"] = accs
print("held-out accuracy on clean labels, mean +- sd over 20 seeds")
print(f"{'noise':>6} {'update':>7} " + " ".join(f"{'q=' + str(q):>14}" for q in QS))
for noise in NOISES:
    for name in VARIANTS:
        cells = [f"{np.mean(out[f'{noise}|{name}|{q}']) * 100:6.2f} +-{np.std(out[f'{noise}|{name}|{q}']) * 100:4.2f}"
                 for q in QS]
        print(f"{noise * 100:5.0f}% {name:>7} " + " ".join(f"{c:>14}" for c in cells))
spread = max(np.ptp([np.mean(out[f"{n}|{v}|{q}"]) for q in QS]) for n in NOISES for v in VARIANTS)
print(f"\nlargest gap between any two q (same noise, same update): {spread * 100:.2f} points")
json.dump(out, open(sys.argv[1], "w"))
