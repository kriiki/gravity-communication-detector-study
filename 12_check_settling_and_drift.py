"""Settling and drift checks suggested by Dr Woffinden (UQ): is the scatter smaller when the counterweight has not moved (runs of equal bits),
does the noise recover after the message, and does the scatter survive when window means one minute apart are differenced (drift cancels)?
Also prints variance-ratio tests, a level-dependence check and the UTC time window of the message (for a seismic-catalogue check)."""
import numpy as np
import os
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "01_reproduce_decoding.py")).read().split("# ---- decode ----")[0])      # th (h), gCor (nm/s^2), tBits, tLet, tStart, fs
word = "Gravity"; expected = np.array([1,0,1,0,1,0,1] + [int(b) for c in word for b in format(ord(c), "07b")] + [1,0,1,0,1,0,1])
rng = np.random.default_rng(0)
def win(i0h, i1h):                                   # samples with th in [i0h, i1h)
    return (th >= i0h) & (th < i1h)
# ---- per-bit statistics in the authors' final 25 s window ----
mean_w, sd_w = [], []
for i in range(63):
    m = win(tBits[i] + 35/3600, tBits[i] + 60/3600); x = gCor[m]; t = th[m] * 3600
    p = np.polyfit(t, x, 1); mean_w.append(x.mean()); sd_w.append((x - np.polyval(p, t)).std(ddof=2))
mean_w, sd_w = np.array(mean_w), np.array(sd_w)
prev = np.r_[0, expected[:-1]]; move = expected != prev
run = np.ones(63, int)
for i in range(1, 63): run[i] = run[i-1] + 1 if expected[i] == expected[i-1] else 1
res = np.where(expected == 1, mean_w - mean_w[expected == 1].mean(), mean_w - mean_w[expected == 0].mean())   # level removed
# background reference: same-length windows on the pre-message stretch and the post-message stretch
def bg_stats(mask_t0, mask_t1):
    ms, ss = [], []; t0 = mask_t0
    while t0 + 25/3600 <= mask_t1:
        m = win(t0, t0 + 25/3600); x = gCor[m]; t = th[m] * 3600; p = np.polyfit(t, x, 1)
        ms.append(x.mean()); ss.append((x - np.polyval(p, t)).std(ddof=2)); t0 += 25/3600
    return np.array(ms), np.array(ss)
pre_m, pre_s = bg_stats(th[0], tStart); post_m, post_s = bg_stats(tLet[-1] + 36/3600, th[-1])
print("=== reference: background windows of the same 25 s length ===")
print("pre-message : n=%d  window-mean sd=%.2f  within-window sample sd=%.2f" % (len(pre_m), pre_m.std(ddof=1), pre_s.mean()))
print("post-message: n=%d  window-mean sd=%.2f  within-window sample sd=%.2f" % (len(post_m), post_m.std(ddof=1), post_s.mean()))
def boot_sd(r, n=4000):
    b = [np.std(rng.choice(r, len(r)), ddof=1) for _ in range(n)]; return np.percentile(b, [2.5, 97.5])
print("\n=== Test 1: bits where the counterweight MOVED vs bits where it stayed put (same bit as the previous one) ===")
for name, mask in [("moved this minute", move), ("stayed put", ~move)]:
    r = res[mask]; lo, hi = boot_sd(r)
    print("%-18s n=%2d | window-mean scatter sd=%.2f (95%% bootstrap %.1f-%.1f) | within-window sample sd=%.2f" % (name, mask.sum(), r.std(ddof=1), lo, hi, sd_w[mask].mean()))
print("\nby position in a run of equal bits (1 = first bit after a change, 2 = second, ...):")
for k in (1, 2, 3, 4):
    mask = run == k
    if mask.sum() > 2: print("  position %d: n=%2d | window-mean scatter sd=%.2f | within-window sample sd=%.2f" % (k, mask.sum(), res[mask].std(ddof=1), sd_w[mask].mean()))
print("\nlevel check among bits that stayed put:  '0' bits n=%d sd=%.2f | '1' bits n=%d sd=%.2f" % (((~move) & (expected == 0)).sum(), res[(~move) & (expected == 0)].std(ddof=1), ((~move) & (expected == 1)).sum(), res[(~move) & (expected == 1)].std(ddof=1)))
print("runs of 3 or more equal bits (start bit index, length):", [(i - run[i] + 1, run[i]) for i in range(63) if run[i] >= 3 and (i == 62 or run[i+1] == 1)])
# ---- Test 2: does the noise return to the pre-message level after the message? ----
print("\n=== Test 2: noise in 2-minute blocks, before the message and after it (corrected data, sample sd after removing a line) ===")
def blocks(t0, t1, label):
    t = t0; out = []
    while t + 120/3600 <= t1:
        m = win(t, t + 120/3600); x = gCor[m]; tt = th[m] * 3600; p = np.polyfit(tt, x, 1); out.append((t, (x - np.polyval(p, tt)).std(ddof=2))); t += 120/3600
    print("%-12s" % label + "  ".join("%.1f" % s for _, s in out)); return np.array([s for _, s in out])
pre_b = blocks(th[0], tStart, "before msg:"); post_b = blocks(tLet[-1] + 36/3600, th[-1], "after msg:")
print("mean sd before = %.2f | first 2 blocks after = %.2f | last 2 blocks after = %.2f" % (pre_b.mean(), post_b[:2].mean(), post_b[-2:].mean()))

# ---- Test 3: drift-robust check. Differences of window means one minute apart (the drift cancels in a difference) ----
def wm_at(t0): 
    m = win(t0 + 35/3600, t0 + 60/3600); return gCor[m].mean()
# background: window means at the same phase, 60 s apart, in the pre-message and post-message stretches
def bg_pairs(t_a, t_b):
    ts = np.arange(t_a, t_b - 60/3600, 60/3600); w = np.array([wm_at(t) for t in ts]); return np.diff(w)
dbg = np.r_[bg_pairs(th[0], tStart), bg_pairs(tLet[-1] + 36/3600, th[-1])]
stay = np.array([mean_w[i] - mean_w[i-1] for i in range(1, 63) if expected[i] == expected[i-1]])
two = np.array([mean_w[i] - mean_w[i-2] for i in range(2, 63) if expected[i] == expected[i-2] and expected[i-1] != expected[i]])
def rep(name, d):
    b = [np.std(rng.choice(d, len(d)), ddof=1) / np.sqrt(2) for _ in range(4000)]
    print("%-52s n=%3d | per-window noise = sd(diff)/sqrt2 = %.2f (95%% bootstrap %.1f-%.1f)" % (name, len(d), d.std(ddof=1) / np.sqrt(2), *np.percentile(b, [2.5, 97.5])))
print("\n=== Test 3: drift-robust comparison (window means one minute apart) ===")
rep("background, consecutive minutes (pre + post message)", dbg)
rep("message, bits that stayed put (no movement between)", stay)
rep("message, two minutes apart with two moves in between", two)

# ---- Extra work: proper variance-ratio tests, level dependence, and the time window for a seismic check ----
from scipy import stats
import datetime
def ratio_test(a, b, label):
    va, vb = a.var(ddof=1), b.var(ddof=1); F = va / vb; p_F = stats.f.sf(F, len(a) - 1, len(b) - 1)
    p_half = stats.f.sf(F, max((len(a) - 1) // 2, 1), max((len(b) - 1) // 2, 1))            # conservative: half the degrees of freedom (consecutive differences overlap)
    pool = np.r_[a, b]; cnt = 0
    for _ in range(20000):
        pm = rng.permutation(pool); cnt += pm[:len(a)].var(ddof=1) / pm[len(a):].var(ddof=1) >= F
    print("%-46s variance ratio=%.2f | F-test p=%.3f | conservative p=%.3f | permutation p=%.3f" % (label, F, p_F, p_half, cnt / 20000))
print("\n=== Variance-ratio tests on window-mean differences, message vs background (one-sided: message noisier) ===")
ratio_test(stay, dbg, "stayed-put pairs vs background")
ratio_test(two, dbg, "two-moves-apart pairs vs background")
ratio_test(np.r_[stay, two], dbg, "both message sets together vs background")
a1, a0 = res[(~move) & (expected == 1)], res[(~move) & (expected == 0)]
print("\nLevel dependence among stayed-put bits (spring-extension idea): '1' sd=%.2f (n=%d) vs '0' sd=%.2f (n=%d), variance ratio %.2f, two-sided F-test p=%.2f" % (
    a1.std(ddof=1), len(a1), a0.std(ddof=1), len(a0), a1.var(ddof=1) / a0.var(ddof=1), 2 * min(stats.f.sf(a1.var(ddof=1) / a0.var(ddof=1), len(a1) - 1, len(a0) - 1), stats.f.cdf(a1.var(ddof=1) / a0.var(ddof=1), len(a1) - 1, len(a0) - 1))))
t0 = tdt[0] if "tdt" in dir() else None
if t0 is not None:
    ms = t0 + datetime.timedelta(hours=float(tBits[0])); me = t0 + datetime.timedelta(hours=float(tBits[63]))
    print("\nRecording starts %s UTC; message runs %s to %s UTC (Brisbane local = UTC+10: %s to %s)" % (t0.strftime("%Y-%m-%d %H:%M"), ms.strftime("%H:%M"), me.strftime("%H:%M"), (ms + datetime.timedelta(hours=10)).strftime("%d %b %H:%M"), (me + datetime.timedelta(hours=10)).strftime("%d %b %H:%M")))
