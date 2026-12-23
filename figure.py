import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stats import TASKS, per_seed
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"tmaze": "T-Maze", "add": "Add", "scattered_copy": "Scattered Copy"}
BARS = [("fifo", "released", "#f47230", "Released training rule"), ("norepeat", "norepeat", "#00b894", "Released inference rule, own policy"), ("copies", "released", "#257de0", "Proposed: copies go first")]
fig, ax = plt.subplots(1, len(TASKS), figsize=(7.1, 2.7), sharey=True)
for x, t in zip(ax, TASKS):
    for i, h in enumerate(((1, 0), (5, 0))):
        for d, (rule, pol, c, name) in zip((-.27, 0, .27), BARS):
            s = list(per_seed(t, h, rule, pol).values())
            m = 100 * sum(s) / len(s)
            x.bar(i + d, m, .24, color=c, label=name if not i else None)
            x.scatter([i + d + (k - (len(s) - 1) / 2) * .018 for k in range(len(s))], [100 * v for v in s], s=5, color="#222", zorder=3, linewidths=0)
            x.text(i + d, 106, f"{m:.0f}", ha="center", fontsize=8.5, color="#222")
    x.set_title(NAMES[t], fontsize=10, pad=12); x.set_xticks((0, 1), ("Each frame\nonce", "Each frame\n5 times")); x.set_ylim(0, 104); x.set_yticks(range(0, 101, 25))
ax[0].set_ylabel("Success rate (%)")
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncols=3, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig("figure.png", dpi=300)
