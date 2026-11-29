"""Build the manuscript tables and plots from archived endpoint summaries."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "results.json").read_text())
OUT = ROOT / "exhibits"
OUT.mkdir(exist_ok=True)
ARMS = ["novel", "reuse", "analytic_eubo", "qeubo"]

def table(name, rows):
    (OUT / (name + ".tex")).write_text(
        "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows) + "\n", encoding="utf-8")

def mean(rows, arm, field):
    return np.mean([r[arm][field] for r in rows])

def delta(rows):
    return np.array([r["novel"]["regret"] - r["reuse"]["regret"] for r in rows])

def interval(d):
    sampled = np.random.default_rng(20261129).choice(d, (100000, len(d)), replace=True)
    return np.quantile(sampled.mean(axis=1), [.025,.975])

def bounds(lo,hi):
    return f"$[{lo:.4f}, {hi:.4f}]$"

b = DATA["branin"]
combined = b["previous"] + b["new"]
h = DATA["fresh_h"]
assert len({r["seed"] for r in combined}) == len(combined) == 24
assert sum(r["seed"] == 34703001 for r in combined) == 1
assert sum(r["seed"] == 11628116 for r in DATA["risk"]) == 1
assert {r["seed"] for r in DATA["risk"]}.isdisjoint(r["seed"] for r in h["per_seed"])
cells=[]
for label,rows in [("Hartmann6, fresh",h["per_seed"]),("Branin2, first",b["previous"]),("Branin2, extension",b["new"]),("Branin2, pooled",combined),("Branin2, extension$^*$",[r for r in b["new"] if r["seed"]!=34703001]),("Branin2, pooled$^*$",[r for r in combined if r["seed"]!=34703001])]:
    d=delta(rows)
    ci = h["ci95"] if label.startswith("Hartmann") else interval(d)
    if label=="Branin2, first":
        ci=[-.08994216358594717,.003965140044352512]
    cells.append([label,len(rows),*[f"{mean(rows,a,'regret'):.4f}" for a in ARMS], "$%+.4f$" % d.mean(),bounds(*ci)])
table("replication",cells)
grid=[]
for task,prices in DATA["screen"].items():
    for price,cell in prices.items():
        grid.append(["Hartmann6" if task=="hartmann6" else "Branin2",price,*[f"{cell['methods'][a]['regret']:.4f}" for a in ARMS],
                     bounds(*cell["ci95"]),f"{cell['methods']['novel']['labels']:.1f}/{cell['methods']['reuse']['labels']:.1f}"])
table("grid",grid)
table("transfer",[[t.capitalize(),*[f"{m[a]['regret_mean']:.4f} / {m[a]['cost_mean']:.0f}" for a in ("novel","analytic_eubo","qeubo")]] for t,m in DATA["transfer"].items()])
table("individual",[[r["seed"], *[f"{r[a]['regret']:.4f}" for a in ARMS],"$%+.4f$" % delta([r])[0]] for r in combined])
fig,axes=plt.subplots(1,2,figsize=(7.5,2.7),layout="constrained")
for ax,(name,rows,gap) in zip(axes,[("Hartmann6, price ×4",h["per_seed"],"34701010"),("Branin2, price ×8",combined,"34703001")]):
    for i,r in enumerate(rows):
        marker="o" if i<12 else "^"
        color="#195c78" if i<12 else "#a4461d"
        y=delta([r])[0]
        ax.scatter(i+1,y,c=color,marker=marker,s=21,zorder=3)
        if str(r["seed"])==gap:
            ax.annotate(gap,(i+1,y),xytext=(-5,8 if y<0 else -14),textcoords="offset points",ha="right",fontsize=7)
    ax.axhline(0,color="#51585c",lw=.8)
    ax.axhline(delta(rows).mean(),color="#195c78",ls="--",lw=.9)
    ax.set(xlabel="Paired seed (run order)",title=name)
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",alpha=.16)
axes[0].set_ylabel("Regret difference")
fig.savefig(OUT/"paired.pdf",bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.25), layout="constrained")
for ax, (task, cells) in zip(axes, DATA["screen"].items()):
    prices = [float(k) for k in cells]
    means = [v["regret_diff"] for v in cells.values()]
    ci = np.array([v["ci95"] for v in cells.values()])
    ax.axhline(0, color="#555555", lw=.8)
    ax.vlines(prices, ci[:, 0], ci[:, 1], color="#195c78", linewidth=2)
    ax.scatter(prices, means, color="#195c78", s=22, zorder=3)
    ax.set(xscale="log", title="Hartmann6 (raw)" if task=="hartmann6" else "Branin2 (standardized)",
           xlabel="Candidate cost multiplier", xlim=(.18, 10.5))
    ax.set_xticks(prices, list(cells))
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y", alpha=.16)
axes[0].set_ylabel("Mean regret difference")
fig.savefig(OUT/"prices.pdf", bbox_inches="tight")
plt.close(fig)
