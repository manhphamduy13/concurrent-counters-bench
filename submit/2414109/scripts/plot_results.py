import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 8.5,
    "figure.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLORS = {
    "Mutex_Lock": "#1f77b4",
    "Spinlock_TAS": "#ff7f0e",
    "Spinlock_TTAS": "#2ca02c",
    "Spinlock_Ticket": "#d62728",
    "CAS_Strong": "#9467bd",
    "CAS_Weak": "#8c564b",
    "CAS_Backoff_Pause": "#e377c2",
    "FAA_SeqCst": "#7f7f7f",
    "FAA_Relaxed": "#bcbd22",
    "Sharded_Padded": "#17becf",
}

MARKERS = {
    "Mutex_Lock": "o",
    "Spinlock_TAS": "s",
    "Spinlock_TTAS": "^",
    "Spinlock_Ticket": "D",
    "CAS_Strong": "v",
    "CAS_Weak": "<",
    "CAS_Backoff_Pause": ">",
    "FAA_SeqCst": "P",
    "FAA_Relaxed": "X",
    "Sharded_Padded": "*",
}

df_scale = pd.read_csv("results/benchmark_scalability.csv")
df_strong = pd.read_csv("results/benchmark_strong_scaling.csv")
df_backoff = pd.read_csv("results/benchmark_backoff.csv")
df_sleep = pd.read_csv("results/benchmark_sleep_backoff.csv")

# Fig 1: Execution Time vs Thread Count (Weak Scaling)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

for name, grp in df_scale.groupby("counter", sort=False):
    grp = grp.sort_values("threads")
    c = COLORS.get(name, None)
    m = MARKERS.get(name, "o")
    ax1.plot(grp["threads"], grp["median_ms"], marker=m, color=c, linewidth=1.8, label=name)
    ax2.plot(grp["threads"], grp["median_ms"], marker=m, color=c, linewidth=1.8, label=name)

ax1.set_title("Execution Time vs. Thread Count (Linear Scale)")
ax1.set_xlabel("Number of Threads")
ax1.set_ylabel("Median Execution Time (ms)")
ax1.set_xticks([1, 2, 4, 8, 16])

ax2.set_title("Execution Time vs. Thread Count (Log Scale)")
ax2.set_xlabel("Number of Threads")
ax2.set_ylabel("Median Execution Time (ms, log)")
ax2.set_xticks([1, 2, 4, 8, 16])
ax2.set_yscale("log")
ax2.legend(bbox_to_anchor=(1.02, 0.5), loc="center left", ncol=1, frameon=True)

plt.tight_layout()
plt.savefig("figures/fig1_scalability_time.png", bbox_inches="tight")
plt.close()

# Fig 2: Throughput vs Thread Count
fig, ax = plt.subplots(figsize=(9.8, 5.0))
for name, grp in df_scale.groupby("counter", sort=False):
    grp = grp.sort_values("threads")
    ax.plot(grp["threads"], grp["throughput_mops"],
            marker=MARKERS.get(name, "o"),
            color=COLORS.get(name, None),
            linewidth=1.9, label=name)

ax.set_title("Throughput vs. Thread Count (250,000 ops/thread)")
ax.set_xlabel("Number of Threads")
ax.set_ylabel("Throughput (Mops/s, log scale)")
ax.set_xticks([1, 2, 4, 8, 16])
ax.set_yscale("log")
ax.legend(bbox_to_anchor=(1.02, 0.5), loc="center left", ncol=1, frameon=True)
plt.tight_layout()
plt.savefig("figures/fig2_throughput.png", bbox_inches="tight")
plt.close()

# Fig 3: Strong Scaling (Fixed Total 2M ops)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

for name, grp in df_strong.groupby("counter", sort=False):
    grp = grp.sort_values("threads")
    t1 = grp[grp["threads"] == 1]["median_ms"].values[0]
    speedup = t1 / grp["median_ms"]
    c = COLORS.get(name, None)
    m = MARKERS.get(name, "o")
    ax1.plot(grp["threads"], grp["median_ms"], marker=m, color=c, linewidth=1.8, label=name)
    ax2.plot(grp["threads"], speedup, marker=m, color=c, linewidth=1.8, label=name)

ax2.plot([1, 2, 4, 8], [1, 2, 4, 8], "k--", alpha=0.5, label="Ideal Linear Speedup")

ax1.set_title("Strong Scaling: Execution Time (2M Total Ops)")
ax1.set_xlabel("Number of Threads")
ax1.set_ylabel("Median Execution Time (ms, log)")
ax1.set_xticks([1, 2, 4, 8, 16])
ax1.set_yscale("log")

ax2.set_title("Strong Scaling: Speedup Relative to 1 Thread")
ax2.set_xlabel("Number of Threads")
ax2.set_ylabel("Speedup (T1 / Tn)")
ax2.set_xticks([1, 2, 4, 8, 16])
ax2.legend(loc="upper left", ncol=2, frameon=True)

plt.tight_layout()
plt.savefig("figures/fig3_strong_scaling.png", bbox_inches="tight")
plt.close()

# Fig 4: Exponential Backoff Study (Pause Tuning & Sleep Comparison)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

x = np.arange(len(df_backoff))
backoff_colors = ["#8c564b", "#e377c2", "#d6616b", "#ce6dbd", "#a55194", "#7b4173", "#5254a3", "#393b79"]
bars = ax1.bar(x, df_backoff["median_ms"], yerr=df_backoff["stddev_ms"],
               capsize=4, color=backoff_colors[:len(df_backoff)],
               edgecolor="black", linewidth=0.6)
ax1.errorbar([], [], yerr=[], fmt="none", ecolor="black", capsize=4, label="Error bars: ±1 SD")
ax1.set_xticks(x)
ax1.set_xticklabels(df_backoff["variant"], rotation=25, ha="right")
ax1.set_ylabel("Median Execution Time (ms)")
ax1.set_title("CAS Exponential Backoff (cpu_relax) Tuning @ 8 Threads (±1 SD)")
y_max = (df_backoff["median_ms"] + df_backoff["stddev_ms"]).max()
ax1.set_ylim(0, y_max * 1.12)
ax1.legend(loc="upper right", frameon=True)
for bar, err in zip(bars, df_backoff["stddev_ms"]):
    h = bar.get_height()
    y_top = h + err
    ax1.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, y_top),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

for name, grp in df_sleep.groupby("variant", sort=False):
    grp = grp.sort_values("threads")
    ax2.plot(grp["threads"], grp["median_ms"], marker="o", linewidth=1.8, label=name)
ax2.set_title("Pause vs. sleep_for(ns) Backoff (1,000 ops/thread)")
ax2.set_xlabel("Number of Threads")
ax2.set_ylabel("Median Execution Time (ms, log)")
ax2.set_xticks([1, 2, 4, 8])
ax2.set_yscale("log")
ax2.legend(loc="best", frameon=True)

plt.tight_layout()
plt.savefig("figures/fig4_backoff_comparison.png", bbox_inches="tight")
plt.close()

print("Generated all 4 figures in figures/")
