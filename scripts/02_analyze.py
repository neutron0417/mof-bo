"""Score finished campaigns and draw the figures. Labels are read here only after all runs end."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "font.size": 12})  # falls back if Arial missing
ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load(open(ROOT / "config.yaml"))
pool = pd.read_csv(ROOT / cfg["data"]["pool_csv"])
Y = pool[cfg["target"]["column"]].to_numpy()
Q = pool[cfg["constraint"]["column"]].to_numpy()
CMAX = cfg["constraint"]["max_value"]
FEAS = Q <= CMAX
B = cfg["campaign"]["budget"]
N = len(Y)

thr = np.quantile(Y[FEAS], 1 - cfg["target"]["top_fraction"])
TARGET = FEAS & (Y >= thr)
K = int(TARGET.sum())
best_feasible = Y[FEAS].max()
best_any = Y.max()

LABEL = {"random": "Random", "ei": "EI (ignores constraint)", "ei_pof": "EI × PoF"}
COLOR = {"random": "#7f7f7f", "ei": "#d62728", "ei_pof": "#1f77b4"}
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
RES = ROOT / "results"

rows, curves, hitcurves, infeas = [], {}, {}, {}
for m in cfg["campaign"]["methods"]:
    cur, hits, inf = [], [], []
    for s in cfg["campaign"]["seeds"]:
        r = np.load(RES / "runs" / f"{m}_seed{s:02d}.npz")
        idx = r["idx"]
        yb = np.where(FEAS[idx], Y[idx], 0.0)                   # infeasible queries add nothing
        cur.append(np.maximum.accumulate(yb))
        h = np.flatnonzero(TARGET[idx])
        n_hit = int(h[0]) + 1 if len(h) else B + 1              # B+1 = not found (censored)
        hits.append(n_hit)
        inf.append(np.cumsum(~FEAS[idx]))
        rows.append({"method": m, "seed": s, "n_hit": n_hit, "found": n_hit <= B,
                     "best_feasible_at_budget": cur[-1][-1], "n_infeasible": int((~FEAS[idx]).sum())})
    curves[m], hitcurves[m], infeas[m] = np.array(cur), np.array(hits), np.array(inf)

df = pd.DataFrame(rows)
df.to_csv(RES / "per_seed.csv", index=False)
exp_random = (N + 1) / (K + 1)   # expected queries for random search without replacement
summ = df.groupby("method").agg(found_rate=("found", "mean"), n_hit_mean=("n_hit", "mean"),
                                n_hit_median=("n_hit", "median"),
                                best_mean=("best_feasible_at_budget", "mean"),
                                best_std=("best_feasible_at_budget", "std"),
                                n_infeasible_mean=("n_infeasible", "mean")).reset_index()
summ["AF_vs_random_mean"] = df[df.method == "random"].n_hit.mean() / summ["n_hit_mean"]
summ["AF_vs_random_expected"] = exp_random / summ["n_hit_mean"]
summ.to_csv(RES / "summary.csv", index=False)

with open(RES / "headline.txt", "w") as f:
    f.write(f"pool N={N}, feasible={FEAS.sum()} ({FEAS.mean():.1%}), Q_st<= {CMAX} kcal/mol\n")
    f.write(f"top-1% feasible threshold = {thr:.3f} mmol/g, K = {K} target MOFs\n")
    f.write(f"best feasible = {best_feasible:.3f}, best overall = {best_any:.3f} mmol/g\n")
    f.write(f"expected random queries to first hit (N+1)/(K+1) = {exp_random:.1f}\n")
    f.write("n_hit counts censored campaigns (not found in budget) as budget+1 = %d\n\n" % (B + 1))
    f.write(summ.round(3).to_string(index=False) + "\n")
print(open(RES / "headline.txt").read())

x = np.arange(1, B + 1)
seeds_n = len(cfg["campaign"]["seeds"])

# 1. best-so-far
fig, ax = plt.subplots(figsize=(7, 4.5))
for m, c in curves.items():
    mu, sd = c.mean(0), c.std(0)
    ax.plot(x, mu, color=COLOR[m], label=LABEL[m], lw=2)
    ax.fill_between(x, mu - sd, mu + sd, color=COLOR[m], alpha=0.15)
ax.axhline(best_feasible, ls="--", color="k", lw=1, label="Best feasible in pool")
ax.axhline(thr, ls=":", color="k", lw=1, label="Top-1% threshold")
ax.axvline(cfg["campaign"]["n_start"], color="0.6", lw=0.8)
ax.set_xlabel("Queries (incl. 10 random starts)")
ax.set_ylabel("Best feasible CO$_2$ uptake (mmol/g)")
ax.legend(frameon=False, fontsize=10, loc="lower right")
ax.set_title(f"Mean ± std over {seeds_n} seeds", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "best_so_far.png", dpi=200); plt.close(fig)

# 2. fraction of campaigns that have found a top-1% feasible MOF
fig, ax = plt.subplots(figsize=(7, 4.5))
for m, h in hitcurves.items():
    ax.step(x, [(h <= k).mean() for k in x], where="post", color=COLOR[m], lw=2, label=LABEL[m])
xs = np.arange(1, B + 1)
p_rand = 1 - np.cumprod([(N - K - i) / (N - i) for i in range(B)])
ax.plot(xs, p_rand, color="#7f7f7f", ls=":", lw=1.2, label="Random (exact expectation)")
ax.set_xlabel("Queries"); ax.set_ylabel("Fraction of campaigns with a hit")
ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=10, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "hit_fraction.png", dpi=200); plt.close(fig)

# 3. where plain EI goes wrong: cumulative infeasible queries
fig, ax = plt.subplots(figsize=(7, 4.5))
for m, c in infeas.items():
    mu, sd = c.mean(0), c.std(0)
    ax.plot(x, mu, color=COLOR[m], lw=2, label=LABEL[m])
    ax.fill_between(x, mu - sd, mu + sd, color=COLOR[m], alpha=0.15)
ax.set_xlabel("Queries"); ax.set_ylabel("Cumulative infeasible queries (Q$_{st}$ > 7)")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "infeasible_queries.png", dpi=200); plt.close(fig)

# 4. the trade-off in the pool, with the queries of one seed overlaid
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(Q[FEAS], Y[FEAS], s=4, color="0.75", label="Feasible")
ax.scatter(Q[~FEAS], Y[~FEAS], s=4, color="#f2b5b5", label="Infeasible")
for m in ["ei", "ei_pof"]:
    idx = np.load(RES / "runs" / f"{m}_seed00.npz")["idx"][cfg["campaign"]["n_start"]:]
    ax.scatter(Q[idx], Y[idx], s=14, facecolor="none", edgecolor=COLOR[m], lw=0.9,
               label=f"{LABEL[m]} queries (seed 0)")
ax.axvline(CMAX, color="k", ls="--", lw=1)
ax.set_xlabel("Heat of adsorption Q$_{st}$ (kcal/mol)")
ax.set_ylabel("CO$_2$ uptake (mmol/g)")
ax.legend(frameon=False, fontsize=9, markerscale=1.5)
fig.tight_layout(); fig.savefig(FIG / "pool_tradeoff.png", dpi=200); plt.close(fig)

# 5. per-seed curves for EI x PoF, to show stalls
fig, ax = plt.subplots(figsize=(7, 4.5))
for row, h in zip(curves["ei_pof"], hitcurves["ei_pof"]):
    ax.plot(x, row, color=COLOR["ei_pof"] if h <= B else "#ff7f0e", lw=1, alpha=0.7)
ax.axhline(thr, ls=":", color="k", lw=1)
ax.set_xlabel("Queries"); ax.set_ylabel("Best feasible CO$_2$ uptake (mmol/g)")
ax.set_title("EI × PoF, each seed (orange = no top-1% hit)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "per_seed_eipof.png", dpi=200); plt.close(fig)
print("figures saved to figures/")
