"""
Finding a motif shared by two sensors
=====================================

Two of the three sensors below record the same event twice. The third sensor
records unrelated noise. Comparing all three sensors together obscures the
match. The two-dimensional matrix profile can find it without knowing which
two sensors to use.
"""

import matplotlib.pyplot as plt
import numpy as np

from tslearn.matrix_profile import MatrixProfile

rng = np.random.RandomState(42)
series = rng.normal(size=(160, 3))
length = 24
starts = (18, 101)
t = np.linspace(0, 2 * np.pi, length, endpoint=False)
for start in starts:
    series[start:start + length, 0] = 2 * np.sin(t)
    series[start:start + length, 1] = 2 * np.cos(2 * t)

# %%
# Column 1 measures the closest match over pairs of sensors. Both sensors
# must match at the same start position. Column 2 uses all three sensors.

profile = MatrixProfile(subsequence_length=length).fit_transform([series])[0]

fig, axes = plt.subplots(4, 1, sharex=True, figsize=(9, 6),
                         gridspec_kw={"height_ratios": [1, 1, 1, 2]})
for i, ax in enumerate(axes[:3]):
    ax.plot(series[:, i], color="0.25")
    ax.set_ylabel(f"Sensor {i + 1}")
    for start in starts:
        ax.axvspan(start, start + length - 1, color="C0", alpha=0.15)

axes[-1].plot(profile[:, 2], label="All three sensors", color="C1")
axes[-1].plot(profile[:, 1], label="Best two sensors", color="C0")
axes[-1].scatter(starts, profile[list(starts), 1], color="C0")
axes[-1].set_ylabel("Mean distance")
axes[-1].set_xlabel("Window start")
axes[-1].legend(loc="lower right")
fig.tight_layout()
plt.show()

# %%
# The two-sensor distance reaches zero at both highlighted starts. Each
# column counts how many sensors must agree. It does not identify them.
