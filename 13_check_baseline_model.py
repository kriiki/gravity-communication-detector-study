"""How much does the choice of drift model matter during the message? The authors fit the drift only to the background and the two longest runs of zeros,
so the baseline between them is unconstrained. Compares polynomial choices and splits the excess scatter of the bit windows into slow and faster parts."""
import numpy as np
import os
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "01_reproduce_decoding.py")).read().split("# ---- decode ----")[0])      # th (h), gTide (m/s^2, tide corrected), tBits, tLet, tStart
word = "Gravity"; expected = np.array([1,0,1,0,1,0,1] + [int(b) for c in word for b in format(ord(c), "07b")] + [1,0,1,0,1,0,1])
fit = (th < tLet[0]) | (th > tLet[-1] + 0.01) | ((th > 0.857) & (th < 0.91)) | ((th > 0.605) & (th < 0.64))
grid = np.linspace(tBits[0], tBits[63], 400)
p4 = np.polyfit(th[fit], gTide[fit], 4); p2 = np.polyfit(th[fit], gTide[fit], 2); p3 = np.polyfit(th[fit], gTide[fit], 3)
d42 = (np.polyval(p4, grid) - np.polyval(p2, grid)) / 1e-9; d43 = (np.polyval(p4, grid) - np.polyval(p3, grid)) / 1e-9
print("Baseline model spread across the message (0.46-1.52 h), nm/s^2:")
print("  quartic minus quadratic: rms=%.1f  max=%.1f" % (np.sqrt((d42**2).mean()), np.abs(d42).max()))
print("  quartic minus cubic    : rms=%.1f  max=%.1f" % (np.sqrt((d43**2).mean()), np.abs(d43).max()))
gCor = (gTide - np.polyval(p4, th)) / 1e-9
mw = np.array([gCor[(th >= tBits[i] + 35/3600) & (th < tBits[i] + 60/3600)].mean() for i in range(63)])
res = np.where(expected == 1, mw - mw[expected == 1].mean(), mw - mw[expected == 0].mean())
tot = res.var(ddof=1); sens = 1.957**2
for k in (5, 9):
    sm = np.convolve(res, np.ones(k) / k, mode="valid"); slow = sm.var(ddof=1); white_part = sens / k
    print("moving average over %d bits: variance of the slow part = %.2f; expected from sensor noise alone = %.2f; excess slow variance = %.2f of the total excess %.2f" % (k, slow, white_part, slow - white_part, tot - sens))
print("total variance of window-mean residuals=%.2f; sensor-noise-only expectation=%.2f; total excess=%.2f (sd %.2f)" % (tot, sens, tot - sens, np.sqrt(max(tot - sens, 0))))
