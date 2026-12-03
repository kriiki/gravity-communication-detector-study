"""Prof. Davis's 1.4 m scenario: double the distance, so the signal is about 4 times smaller.
The open question is the extra per-bit scatter (about 2.7 nm/s^2 in the real message): does it stay fixed, or shrink with the signal?
Compares a threshold, logistic regression, gradient boosting and Hamming(7,4) coding in four scenarios (synthetic data only)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import synth_gravity as S
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = os.environ.get("OUT_DIR", os.path.join(HERE, "outputs")); os.makedirs(OUT, exist_ok=True)
FS = S.FS; A0 = S.A0; J = S.REAL_JITTER; T0 = time.time()
SIGNAL_DROP = 4.0                      # signal 4x smaller at 1.4 m (Prof. Davis's estimate; the true factor depends on the geometry)
SCENARIOS = {                          # name: (signal amplitude, extra per-bit scatter in nm/s^2)
    "0.7 m (as measured)": (A0, J["level_jitter"]),
    "1.4 m, no extra scatter": (A0 / SIGNAL_DROP, 0.0),
    "1.4 m, scatter shrinks with signal": (A0 / SIGNAL_DROP, J["level_jitter"] / SIGNAL_DROP),
    "1.4 m, scatter stays fixed": (A0 / SIGNAL_DROP, J["level_jitter"]),
}
L30 = int(np.floor(30 * FS))
def feats(x, s0):
    i0 = np.ceil((s0 + 30) * FS).astype(int); X = x[i0[:, None] + np.arange(L30)]
    t = (np.arange(L30) - (L30 - 1) / 2) / FS; mean = X.mean(1)
    slope = (X * t).sum(1) / (t**2).sum(); Xd = X - mean[:, None]; Xt = Xd - slope[:, None] * t; th = L30 // 3
    F = np.abs(np.fft.rfft(Xt, axis=1))**2 / L30; fr = np.fft.rfftfreq(L30, 1 / FS)
    f = np.c_[mean, np.median(X, 1), slope, Xd.std(1), X[:, :th].mean(1), X[:, -th:].mean(1),
              F[:, (fr >= .05) & (fr < .13)].sum(1), F[:, (fr >= .2) & (fr < .7)].sum(1), X.max(1) - X.min(1)]
    j0 = np.ceil((s0 + 35) * FS).astype(int); m35 = x[j0[:, None] + np.arange(46)].mean(1)      # the authors' 25 s window
    return f, m35
Pm = np.array([[1,1,0],[1,0,1],[0,1,1],[1,1,1]]); G = np.c_[np.eye(4, dtype=int), Pm]; H = np.c_[Pm.T, np.eye(3, dtype=int)]
D16 = np.array([[(i >> b) & 1 for b in range(4)] for i in range(16)]); CW = D16 @ G % 2
syn = {int("".join(map(str, H[:, j])), 2): j for j in range(7)}
def hard_decode(r):
    s = r @ H.T % 2; code = s[:, 0] * 4 + s[:, 1] * 2 + s[:, 2]; out = r.copy()
    for sv, pos in syn.items(): out[code == sv, pos] ^= 1
    return out[:, :4]
def soft_decode(y, amp): return D16[np.argmax((y - amp / 2) @ (2 * CW - 1).T, axis=1)]
def gen(bits, amp, lj, seed):
    return S.generate(bits, noise_scale=1.0, amp=amp, lead_s=0, tail_s=60, seed=seed, level_jitter=lj, tau_up=J["tau_up"], tau_dn=J["tau_dn"])

res = {}
for k, (name, (amp, lj)) in enumerate(SCENARIOS.items()):
    rng = np.random.default_rng(100 + k); Xs, ys = [], []
    for c in range(6):                                                     # training data for this scenario
        b = rng.integers(0, 2, 6000); R = gen(b, amp, lj, 9000 + 100 * k + c); Xs.append(feats(R["x"], R["bit_starts"])[0]); ys.append(b)
    Xtr, ytr = np.vstack(Xs), np.concatenate(ys)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
    gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(Xtr, ytr)
    e = dict(thr35=0, thr30=0, lr=0, gb=0, ham_hard=0, ham_soft=0); nb = ni = 0
    for c in range(25):                                                    # test data: 1000 Hamming codewords per chunk
        info = rng.integers(0, 2, (1000, 4)); bits = (info @ G % 2).reshape(-1); R = gen(bits, amp, lj, 50000 + 100 * k + c)
        F, m35 = feats(R["x"], R["bit_starts"])
        e["thr35"] += int(((m35 > amp / 2) != bits).sum()); e["thr30"] += int(((F[:, 0] > amp / 2) != bits).sum())
        e["lr"] += int((lr.predict(F) != bits).sum()); e["gb"] += int((gb.predict(F) != bits).sum())
        e["ham_hard"] += int((hard_decode((m35 > amp / 2).astype(int).reshape(-1, 7)) != info).sum()); e["ham_soft"] += int((soft_decode(m35.reshape(-1, 7), amp) != info).sum())
        nb += len(bits); ni += info.size
    res[name] = dict(amp=float(amp), extra_scatter=float(lj), n_bits=nb, n_info=ni, errors=e)
    print("%-38s amp=%5.1f extra=%4.2f | BER threshold(35-60 s)=%.4f  threshold(30-60 s)=%.4f  logistic=%.4f  boosting=%.4f | info BER Hamming hard=%.2e (%d)  soft=%.2e (%d)  [%.0fs]" % (
        name, amp, lj, e["thr35"] / nb, e["thr30"] / nb, e["lr"] / nb, e["gb"] / nb, e["ham_hard"] / ni, e["ham_hard"], e["ham_soft"] / ni, e["ham_soft"], time.time() - T0), flush=True)
json.dump(res, open(os.path.join(OUT, "distance_scenarios.json"), "w"), indent=1)

names = list(SCENARIOS); lab = [n.replace(", ", ",\n").replace(" (as measured)", "\n(as measured)") for n in names]
keys = [("thr35", "threshold, 25 s window", "n_bits"), ("lr", "logistic regression", "n_bits"), ("gb", "gradient boosting", "n_bits"), ("ham_hard", "Hamming(7,4) hard, 0.57 bit/min", "n_info"), ("ham_soft", "Hamming(7,4) soft, 0.57 bit/min", "n_info")]
fig, ax = plt.subplots(figsize=(12, 5)); w = 0.16; x = np.arange(len(names))
for j, (k, l, nn) in enumerate(keys):
    ax.bar(x + (j - 2) * w, [max(res[n]["errors"][k] / res[n][nn], 2e-6) for n in names], w, label=l)
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8); ax.set_ylabel("bit error rate (floor = none seen)")
ax.set_title("Prof. Davis's 1.4 m scenario: signal 4x smaller, extra scatter fixed or shrinking"); ax.legend(fontsize=8); ax.grid(alpha=.3, which="both", axis="y")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig7_distance_scenarios.png"), dpi=140); print("done %.0fs" % (time.time() - T0))
