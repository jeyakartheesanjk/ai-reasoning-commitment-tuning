"""MINE. A small cold-start lab for the paper's GARL estimator (arXiv 2604.25907, Sec. 4.1), in NumPy.

This is not Google's code and not a language model. It keeps the three parts of the paper's setting:
  * a latent "reasoning trace" z: the model first picks one of R rules, pi(z | x) = softmax(U x)
  * an exact-match answer: L = 9 digits, p(y | x, z) = prod_l softmax(W[z, l] x)[y_l]
    -> at initialisation (U = W = 0) every example has P(correct) = 10**-9, the script's "one in a billion"
  * only (question, answer) pairs: the right rule for a question is never shown
The hidden task: a random teacher of the same shape picks a rule from x and the answer digits from that rule.

Training follows GARL: for each question, sample M traces z_m ~ pi, compute the teacher-forced answer likelihood
w_m = p(y* | x, z_m), and step along  mean_m(w_m * grad log p(z_m, y* | x)) / mean_m(w_m)**q   (eq. 6).
q = 0 is RB-REINFORCE / VeriFree (RL pole), q = 1 is the IWAE estimator of log-marginal-likelihood (SFT-like pole).

Label noise follows the paper's Sec. 5.3: a fraction of training questions get the answer of another random
training question. Test answers are always clean.

Usage: python cold_start_lab.py OUT.json [--quick]   (runs the sweeps used in the video)
       python cold_start_lab.py OUT.json --adam-noise   (follow-up: 20 % noise under Adam, q 0.75 and 1)"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

D, R, L, C = 6, 4, 9, 10
N_TRAIN, N_TEST, M = 2000, 1000, 8


def log_softmax(a, axis=-1):
    a = a - a.max(axis=axis, keepdims=True)
    return a - np.log(np.exp(a).sum(axis=axis, keepdims=True))


def logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def make_task(seed, noise):
    rng = np.random.default_rng(1000 + seed)
    U_t, W_t = rng.standard_normal((R, D + 1)), rng.standard_normal((R, L, C, D + 1))

    def sample(n):
        X = np.hstack([rng.standard_normal((n, D)), np.ones((n, 1))])
        z = (X @ U_t.T).argmax(1)
        Y = np.einsum("rlcd,bd->brlc", W_t, X)[np.arange(n), z].argmax(-1)     # (n, L)
        return X, Y, z

    X, Y, z = sample(N_TRAIN)
    Xt, Yt, zt = sample(N_TEST)
    Yn, noisy = Y.copy(), np.zeros(N_TRAIN, bool)
    if noise > 0:
        idx = rng.choice(N_TRAIN, int(noise * N_TRAIN), replace=False)
        donors = rng.integers(0, N_TRAIN, len(idx))
        Yn[idx] = Y[donors]
        noisy[idx] = (Y[idx] != Y[donors]).any(1)      # a donor with the identical answer is not a wrong label
    return dict(X=X, Y=Yn, Yclean=Y, noisy=noisy, Xt=Xt, Yt=Yt, zt=zt)


def answer_logp(W, X, Y):
    """log p(y | x, z) for every rule z: (B, R), plus the per-digit softmax (B, R, L, C)."""
    ls = log_softmax(np.einsum("rlcd,bd->brlc", W, X))
    lp = np.take_along_axis(ls, Y[:, None, :, None], -1).squeeze(-1).sum(-1)
    return lp, ls


def evaluate(U, W, X, Y):
    lpi = log_softmax(X @ U.T)
    lp, ls = answer_logp(W, X, Y)
    logP = logsumexp(lpi + lp, 1)                                   # exact marginal over the latent rule
    zh = lpi.argmax(1)
    greedy = (ls[np.arange(len(X)), zh].argmax(-1) == Y).all(1)
    return logP, greedy


def run(q, seed, noise=0.0, steps=3000, lr=2.0, opt="sgd", every=25):
    task = make_task(seed, noise)
    X, Y = task["X"], task["Y"]
    rng = np.random.default_rng(seed)
    U, W = np.zeros((R, D + 1)), np.zeros((R, L, C, D + 1))
    if opt == "adam":
        mU, vU, mW, vW = (np.zeros_like(U), np.zeros_like(U), np.zeros_like(W), np.zeros_like(W))
    Y1h = np.eye(C)[Y]                                              # (B, L, C)
    curve, t0 = [], time.time()
    for step in range(steps + 1):
        if step % every == 0:
            lP_te, gr_te = evaluate(U, W, task["Xt"], task["Yt"])
            lP_tr, _ = evaluate(U, W, X, Y)
            curve.append(dict(step=step, test_p1=float(np.exp(lP_te).mean()), test_greedy=float(gr_te.mean()),
                              train_log10P_median=float(np.median(lP_tr) / np.log(10))))
        if step == steps:
            break
        # ---- GARL estimator (eq. 6) -------------------------------------------------------------
        lpi = log_softmax(X @ U.T)
        pi = np.exp(lpi)
        lp, ls = answer_logp(W, X, Y)
        cum = pi.cumsum(1)
        z = (rng.random((N_TRAIN, M, 1)) > cum[:, None, :]).sum(-1).clip(0, R - 1)   # M traces per question
        logw = np.take_along_axis(lp, z, 1)                                          # teacher-forced log w_m
        logwbar = logsumexp(logw, 1) - np.log(M)
        coef = np.exp(logw - np.log(M) - q * logwbar[:, None])                       # w_m / M / wbar**q
        Cz = np.zeros((N_TRAIN, R))
        np.add.at(Cz, (np.repeat(np.arange(N_TRAIN), M), z.ravel()), coef.ravel())
        gU = ((Cz - Cz.sum(1, keepdims=True) * pi).T @ X) / N_TRAIN                  # ascent direction
        gW = np.einsum("br,brlc,bd->rlcd", Cz, Y1h[:, None] - np.exp(ls), X) / N_TRAIN
        if opt == "sgd":
            U += lr * gU
            W += lr * gW
        else:                                                                        # Adam (b1 .9, b2 .999, eps 1e-8)
            for g, m_, v_ in ((gU, mU, vU), (gW, mW, vW)):
                m_ *= 0.9; m_ += 0.1 * g
                v_ *= 0.999; v_ += 0.001 * g * g
            k = step + 1
            U += lr * (mU / (1 - 0.9 ** k)) / (np.sqrt(vU / (1 - 0.999 ** k)) + 1e-8)
            W += lr * (mW / (1 - 0.9 ** k)) / (np.sqrt(vW / (1 - 0.999 ** k)) + 1e-8)
    # final: how much did the model commit to the WRONG (noisy) training answers?
    lP_noisy = evaluate(U, W, X[task["noisy"]], Y[task["noisy"]])[0] if task["noisy"].any() else np.array([])
    lP_true = evaluate(U, W, X[task["noisy"]], task["Yclean"][task["noisy"]])[0] if task["noisy"].any() else np.array([])
    return dict(q=q, seed=seed, noise=noise, steps=steps, lr=lr, opt=opt, seconds=round(time.time() - t0, 1),
                n_noisy=int(task["noisy"].sum()), curve=curve,
                noisy_P_wrong_label=float(np.exp(lP_noisy).mean()) if len(lP_noisy) else None,
                noisy_P_true_label=float(np.exp(lP_true).mean()) if len(lP_true) else None)


def _job(kw):
    return run(**kw)


if __name__ == "__main__":
    out = sys.argv[1]
    quick = "--quick" in sys.argv
    if "--adam-noise" in sys.argv:          # D) follow-up: the noise test under Adam (seed 0; clean runs are in sweep C)
        with ProcessPoolExecutor(2) as ex:
            results = list(ex.map(_job, [dict(q=q, seed=0, noise=0.2, opt="adam", lr=0.02) for q in (0.75, 1.0)]))
        json.dump(dict(runs=results), open(out, "w"))
        print(f"{len(results)} runs -> {out}")
        sys.exit(0)
    seeds = [0] if quick else [0, 1, 2]
    jobs = []
    # A) cold start: which q escape from P = 1e-9 within 3,000 SGD steps (clean labels)
    for q in [0.0, 0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]:
        for s in seeds:
            jobs.append(dict(q=q, seed=s, noise=0.0))
    # B) 20 % label noise vs clean, for the q values that escape
    for q in [0.75, 0.9, 1.0]:
        for s in seeds:
            jobs.append(dict(q=q, seed=s, noise=0.2))
    # C) the same cold start with Adam instead of SGD (optimizer check)
    for q in [0.0, 0.25, 0.5, 0.75, 1.0]:
        jobs.append(dict(q=q, seed=0, noise=0.0, opt="adam", lr=0.02))
    if quick:
        jobs = jobs[:3]
    t0 = time.time()
    with ProcessPoolExecutor(3) as ex:
        results = list(ex.map(_job, jobs))
    json.dump(dict(config=dict(D=D, R=R, L=L, C=C, N_TRAIN=N_TRAIN, N_TEST=N_TEST, M=M), runs=results),
              open(out, "w"))
    print(f"{len(results)} runs in {time.time() - t0:.0f} s -> {out}")
