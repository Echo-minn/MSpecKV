import matplotlib.pyplot as plt
import numpy as np

# Data
prefill = np.array([8192, 16384, 24576, 32768])
baseline = np.array([14.83, 9.79, 6.86, 4.93])
quant = np.array([22.94, 20.50, 22.78, 19.35])
speedup = np.array([1.55, 2.09, 3.39, 3.94])

x = np.arange(len(prefill))
width = 0.35

# Plot
plt.figure()
ax1 = plt.gca()

# Bar plots for throughput
ax1.bar(x - width/2, baseline, width, label="TriForce tok/s", alpha=0.6)
ax1.bar(x + width/2, quant, width, label="MSpecKV tok/s", alpha=0.6)
ax1.set_xlabel("Prefill Length")
ax1.set_ylabel("Throughput (tok/s)")
ax1.set_xticks(x)
ax1.set_xticklabels(prefill)
ax1.set_ylim(0, 28)
ax1.legend(loc="upper left")

# Line plot for speedup
ax2 = ax1.twinx()
ax2.plot(x, speedup, marker="o", label="Speedup (MSpecKV/TriForce)", color='green')
ax2.set_ylabel("Speedup")
ax2.set_ylim(0, 4)
ax2.legend(loc="upper right")

# add speedup = 1 as a horizontal line
ax2.axhline(y=1, color='darkred', linestyle='--', label="Speedup = 1")

plt.title("Throughput and Speedup vs Prefill Length")
plt.tight_layout()

plt.savefig("images/A1.png")