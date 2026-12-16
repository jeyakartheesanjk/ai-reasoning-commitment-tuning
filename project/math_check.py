"""MINE. Two checks of the script's maths against the paper (arXiv 2604.25907, Prop. 2.2):
  loss  l_q(P) = (1 - P**(1-q)) / (1-q)   (l_1 = -log P)      gradient  dl_q = P**(-q) * dl_0 = P**(1-q) * dl_1
1. The amplification numbers narrated in the script (P**(-q) for P = 0.1 and P = 1e-9).
2. Finite-difference check on one logistic-regression example: which J_Q loss does the script's update follow?"""
import numpy as np

print("1) amplification P**(-q), relative to the q=0 (RLVR) gradient")
for P in (0.1, 1e-9):
    print(f"   P = {P:g}: " + ", ".join(f"q={q:g} -> {P**(-q):,.2f}" for q in (0, 0.5, 0.75, 1)))


def lq(P, q):
    return -np.log(P) if q == 1 else (1 - P ** (1 - q)) / (1 - q)


def sig(z):
    return 1 / (1 + np.exp(-z))


rng = np.random.default_rng(0)
x, y = rng.normal(size=2), 1
w = np.array([-0.4, 0.3])                    # a point where P(label) is about 0.48, inside the script's clip range
P = lambda w: sig(x @ w) if y == 1 else 1 - sig(x @ w)


def fd_grad(q, eps=1e-6):                    # numerical gradient of l_q(P(w)) w.r.t. w
    return np.array([(lq(P(w + eps * e), q) - lq(P(w - eps * e), q)) / (2 * eps) for e in np.eye(2)])


p = P(w)
error = sig(x @ w) - y
script = lambda q: (p ** (-q)) * error * x            # the script's Step 6 line, one example, no clipping active
fixed = lambda q: (p ** (1 - q)) * error * x          # FIX: weight P**(1-q) on the log-loss gradient
print(f"\n2) one example, P(label) = {p:.4f}. Max |difference| from the finite-difference gradient of l_q:")
print("   q     script vs l_q    script vs l_(q+1)   FIX vs l_q")
for q in (0.0, 0.5, 0.75, 1.0):
    d1 = np.abs(script(q) - fd_grad(q)).max()
    d2 = np.abs(script(q) - fd_grad(q + 1)).max()
    d3 = np.abs(fixed(q) - fd_grad(q)).max()
    print(f"   {q:<5} {d1:13.2e} {d2:17.2e} {d3:14.2e}")
print("\n   script q=0 is the plain log-loss (q=1 pole, SFT-like); script q=1 is l_2 = 1/P - 1, beyond the paper's range")
