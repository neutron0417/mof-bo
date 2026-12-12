"""Extra figures for the talk. Reads labels only after all campaigns are finished."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.bo import make_gp  # noqa: E402

plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False})
cfg = yaml.safe_load(open(ROOT / "config.yaml"))
pool = pd.read_csv(ROOT / cfg["data"]["pool_csv"])
X = pool[cfg["features"]].to_numpy(float); X = (X - X.mean(0)) / X.std(0)
Y = pool[cfg["target"]["column"]].to_numpy(); Q = pool[cfg["constraint"]["column"]].to_numpy()
CMAX = cfg["constraint"]["max_value"]; FEAS = Q <= CMAX
thr = np.quantile(Y[FEAS], 1 - cfg["target"]["top_fraction"]); TARGET = FEAS & (Y >= thr)
N, K, B, S0 = len(Y), int(TARGET.sum()), cfg["campaign"]["budget"], cfg["campaign"]["n_start"]
SEEDS = cfg["campaign"]["seeds"]
COL = {"random": "#7f7f7f", "ei": "#d62728", "ei_pof": "#1f77b4"}
LAB = {"random": "Random", "ei": "EI (ignores constraint)", "ei_pof": "EI × PoF"}
FIG = ROOT / "figures"
run = lambda m, s: np.load(ROOT / "results" / "runs" / f"{m}_seed{s:02d}.npz")["idx"]
SHORT = ["Volume", "Weight", "Surface area", "Void fraction", "Void volume",
         "Free sphere", "Path sphere", "Included sphere"]


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, dpi=200); plt.close(fig); print("saved", name)


# A1: the trade-off in the pool
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(Q[FEAS & ~TARGET], Y[FEAS & ~TARGET], s=5, color="0.75", label="Feasible (Q$_{st}$ ≤ 7)")
ax.scatter(Q[~FEAS], Y[~FEAS], s=5, color="#f2b5b5", label="Infeasible (Q$_{st}$ > 7)")
ax.scatter(Q[TARGET], Y[TARGET], s=22, color="#1f77b4", label=f"Targets: top 1% feasible (K = {K})")
ax.axvline(CMAX, color="k", ls="--", lw=1)
ax.set_xlabel("Heat of adsorption Q$_{st}$ (kcal/mol)"); ax.set_ylabel("CO$_2$ uptake (mmol/g)")
ax.legend(frameon=False, fontsize=11, loc="upper left")
save(fig, "A1_tradeoff_targets.png")

# A2: the pool and its hidden labels
fig, ax = plt.subplots(figsize=(8, 5))
bins = np.linspace(0, Y.max(), 60)
ax.hist([Y[FEAS], Y[~FEAS]], bins=bins, stacked=True, color=["0.6", "#e88a8a"],
        label=[f"Feasible ({FEAS.sum():,})", f"Infeasible ({(~FEAS).sum():,})"])
ax.axvline(thr, color="#1f77b4", lw=2, label=f"Top-1% feasible threshold ({thr:.2f} mmol/g)")
ax.set_yscale("log"); ax.set_xlabel("CO$_2$ uptake (mmol/g)"); ax.set_ylabel("Number of MOFs (log)")
ax.legend(frameon=False, fontsize=11, title=f"Pool N = {N:,}", title_fontsize=11)
save(fig, "A2_pool_histogram.png")

# A3: what eight pore descriptors can predict (GP fit on 150 random MOFs, tested on the rest)
rng = np.random.default_rng(0); tr = rng.choice(N, 150, replace=False)
te = np.setdiff1d(np.arange(N), tr)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.1]})
r2 = {}
for ax, (name, t, unit) in zip(axes[:2], [("CO$_2$ uptake", Y, "mmol/g"), ("Q$_{st}$", Q, "kcal/mol")]):
    g = make_gp(X.shape[1], 1, 0).fit(X[tr], t[tr]); mu = g.predict(X[te])
    r2[name] = (r2_score(t[te], mu), g.kernel_.k1.k2.length_scale)
    ax.scatter(t[te], mu, s=3, alpha=0.4, color="#1f77b4")
    lo, hi = t.min(), t.max(); ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel(f"True {name} ({unit})"); ax.set_ylabel(f"GP mean ({unit})")
    ax.plot([], [], " ", label=f"R$^2$ = {r2[name][0]:.2f} (n = {len(te):,})")
    ax.legend(frameon=False, fontsize=12, loc="upper left", handlelength=0)
ax = axes[2]
w = 0.38; xs = np.arange(len(SHORT))
for k, (name, c) in enumerate(zip(r2, ["#1f77b4", "#ff7f0e"])):
    ax.barh(xs + (k - 0.5) * w, 1 / r2[name][1], height=w, color=c, label=name)
ax.set_yticks(xs, SHORT); ax.set_xscale("log"); ax.invert_yaxis()
ax.set_xlabel("Relevance = 1 / ARD length scale"); ax.legend(frameon=False, fontsize=11)
for a, lab in zip(axes, "abc"):
    a.text(-0.12, 1.04, lab, transform=a.transAxes, fontsize=15, fontweight="bold")
save(fig, "A3_surrogate.png")
print({k: round(v[0], 3) for k, v in r2.items()})

# A6: the metric, and what chance alone gives
n = np.arange(1, B + 1)
p_hit = 1 - np.cumprod([(N - K - i) / (N - i) for i in range(B)])
exp_r = (N + 1) / (K + 1)
ps0 = pd.read_csv(ROOT / "results" / "per_seed.csv")
r0 = run("random", 0); h0 = int(ps0[(ps0.method == "random") & (ps0.seed == 0)].n_hit.iloc[0])
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axes[0]
ax.axvspan(0.5, S0 + 0.5, color="0.9", label=f"{S0} random starts")
ax.scatter(n[FEAS[r0]], Y[r0][FEAS[r0]], s=14, color="0.45", label="Feasible MOF opened")
ax.scatter(n[~FEAS[r0]], Y[r0][~FEAS[r0]], s=14, color="#e88a8a", label="Infeasible MOF opened")
ax.axhline(thr, color="#1f77b4", lw=1.5, label=f"Target threshold ({thr:.2f} mmol/g)")
ax.scatter([h0], [Y[r0][h0 - 1]], s=220, marker="*", color="#ff7f0e", zorder=5,
           label=f"First target = metric (query {h0})")
ax.set_xlim(0, B); ax.set_ylim(-0.2, 6.2); ax.set_xlabel("Query number (random search, seed 0)")
ax.set_ylabel("CO$_2$ uptake of opened MOF (mmol/g)")
ax.legend(frameon=False, fontsize=10, loc="upper center", ncol=2, scatterpoints=1)
ax = axes[1]
ax.plot(n, p_hit, color=COL["random"], lw=2.5, label="Random search, exact expectation")
ax.axvline(exp_r, color="k", lw=1, ls="--", label=f"Mean queries to first target = {exp_r:.0f}")
ax.axhline(p_hit[-1], color="0.5", lw=1, ls=":", label=f"P(found within {B}) = {p_hit[-1]:.2f}")
ax.set_xlim(0, B); ax.set_ylim(0, 1)
ax.set_xlabel(f"Queries (budget {B})"); ax.set_ylabel("P(first target found)")
ax.legend(frameon=False, fontsize=10, loc="upper left")
for a, lab in zip(axes, "ab"):
    a.text(-0.1, 1.04, lab, transform=a.transAxes, fontsize=15, fontweight="bold")
save(fig, "A6_random_expectation.png")
print("random seed 0 first hit:", h0, "P150:", round(p_hit[-1], 3))

# A8a: infeasible queries sit just past the limit, next to the targets
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
for m in ["random", "ei", "ei_pof"]:
    c = np.array([np.cumsum(~FEAS[run(m, s)]) for s in SEEDS])
    ax.plot(n, c.mean(0), color=COL[m], lw=2, label=LAB[m])
    ax.fill_between(n, c.mean(0) - c.std(0), c.mean(0) + c.std(0), color=COL[m], alpha=0.15)
ax.set_xlabel("Queries"); ax.set_ylabel("Cumulative infeasible queries"); ax.legend(frameon=False, fontsize=11)
ax = axes[1]
inf_q = np.concatenate([run("ei_pof", s)[S0:] for s in SEEDS]); inf_q = inf_q[~FEAS[inf_q]]
bq = np.linspace(4, 10, 37)
ax.hist(Q[TARGET], bins=bq, color="#1f77b4", alpha=0.8, density=True, label="Targets")
ax.hist(Q[inf_q], bins=bq, color="#d62728", alpha=0.55, density=True, label="EI × PoF infeasible queries")
ax.axvline(CMAX, color="k", ls="--", lw=1)
ax.set_xlabel("Q$_{st}$ (kcal/mol)"); ax.set_ylabel("Density"); ax.legend(frameon=False, fontsize=11)
for a, lab in zip(axes, "ab"):
    a.text(-0.1, 1.04, lab, transform=a.transAxes, fontsize=15, fontweight="bold")
save(fig, "A8_boundary.png")
print("ei_pof infeasible: median Qst %.2f, within 7-8: %.0f%%; targets Qst>6: %.0f%%" % (
    np.median(Q[inf_q]), 100 * (Q[inf_q] < 8).mean(), 100 * (Q[TARGET] > 6).mean()))

# A8b: the slowest EI x PoF campaign
ps = pd.read_csv(ROOT / "results" / "per_seed.csv")
slow = int(ps[ps.method == "ei_pof"].sort_values("n_hit").iloc[-1].seed)
idx = run("ei_pof", slow); best = np.maximum.accumulate(np.where(FEAS[idx], Y[idx], 0))
steps = np.flatnonzero(np.diff(best) > 0) + 2
stall_a = steps[steps < 100].max(); stall_b = steps[steps > stall_a].min()
# why it stalled: refit the GPs at every step and see where the best target ranked
from scipy.stats import norm  # noqa: E402
from src.bo import expected_improvement  # noqa: E402
rk, rel = [], []
ks = np.arange(S0, h_slow := int(ps[(ps.method == "ei_pof") & (ps.seed == slow)].n_hit.iloc[0]))
for k in ks:
    q = idx[:k]; c = np.setdiff1d(np.arange(N), q)
    gy = make_gp(X.shape[1], 1, slow).fit(X[q], Y[q]); gq = make_gp(X.shape[1], 1, slow).fit(X[q], Q[q])
    mu, sd = gy.predict(X[c], return_std=True); mc, sc = gq.predict(X[c], return_std=True)
    pof = norm.cdf((CMAX - mc) / np.maximum(sc, 1e-9)); f = FEAS[q]
    score = expected_improvement(mu, sd, Y[q][f].max()) * pof if f.any() else pof
    r = (-score).argsort().argsort() + 1
    rk.append(r[TARGET[c]].min()); rel.append(1 / gy.kernel_.k1.k2.length_scale[7])
rk, rel = np.array(rk), np.array(rel)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
ax = axes[0]
for s in SEEDS:
    i2 = run("ei_pof", s); b2 = np.maximum.accumulate(np.where(FEAS[i2], Y[i2], 0))
    ax.plot(n, b2, color="#ff7f0e" if s == slow else "#9ecae1", lw=2.5 if s == slow else 1, zorder=3 if s == slow else 1)
ax.axhline(thr, color="k", ls=":", lw=1); ax.axvspan(stall_a, stall_b, color="#ff7f0e", alpha=0.1)
ax.set_xlabel("Queries"); ax.set_ylabel("Best feasible CO$_2$ uptake (mmol/g)")
ax.plot([], [], color="#ff7f0e", lw=2.5, label=f"Seed {slow}"); ax.plot([], [], color="#9ecae1", label="Other 19 seeds")
ax.legend(frameon=False, fontsize=11, loc="lower right")
ax = axes[1]
ax.plot(ks + 1, rk, color="#ff7f0e", lw=2)
ax.axhline(1, color="k", ls=":", lw=1)
ax.axvspan(stall_a, stall_b, color="#ff7f0e", alpha=0.1)
ax.set_yscale("log"); ax.invert_yaxis(); ax.set_xlim(0, B)
ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
ax.set_xlabel(f"Query number (seed {slow})"); ax.set_ylabel("Best target's rank in EI × PoF score")
ax = axes[2]
ax.plot(ks + 1, rel, color="#1f77b4", lw=2)
ax.axvspan(stall_a, stall_b, color="#ff7f0e", alpha=0.1)
ax.set_yscale("log"); ax.set_xlim(0, B); ax.set_yticks([0.01, 0.1, 1, 10], ["0.01 (off)", "0.1", "1", "10"])
ax.set_xlabel(f"Query number (seed {slow})"); ax.set_ylabel("Pore-diameter relevance in uptake GP")
for a, lab in zip(axes, "abc"):
    a.text(-0.12, 1.04, lab, transform=a.transAxes, fontsize=15, fontweight="bold")
st = (ks + 1 >= stall_a) & (ks + 1 < stall_b)
print(f"stall: median best-target rank {np.median(rk[st]):.0f}; included-sphere switched off (ls at bound) "
      f"in {np.mean(rel[st] < 0.011):.0%} of stall steps")
save(fig, "A8_stall.png")
w_ = idx[stall_a:stall_b - 1]
print(f"slow seed {slow}: stalled q{stall_a}-q{stall_b}, {len(w_)} queries; infeasible {(~FEAS[w_]).sum()}, "
      f"Qst>6: {(Q[w_] > 6).mean():.0%}, mean uptake {Y[w_].mean():.2f}")

# A9: inside the campaigns the uptake GP is poor across the pool, yet its top picks are good
from scipy.stats import spearmanr  # noqa: E402
r2y, r2q, hit50, base = [], [], [], []
GOOD = 1.5  # mmol/g, "high uptake" for the top-50 check
for s in SEEDS:
    i2 = run("ei_pof", s); m = np.ones(N, bool); m[i2] = False
    gy = make_gp(X.shape[1], 1, s).fit(X[i2], Y[i2]); gq = make_gp(X.shape[1], 1, s).fit(X[i2], Q[i2])
    mu = gy.predict(X[m])
    r2y.append(r2_score(Y[m], mu)); r2q.append(r2_score(Q[m], gq.predict(X[m])))
    top = np.argsort(-mu)[:50]; hit50.append((Y[m][top] >= GOOD).mean()); base.append((Y[m] >= GOOD).mean())
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
jit = np.random.default_rng(1).uniform(-0.12, 0.12, len(SEEDS))
ax = axes[0]
ax.scatter(np.zeros(len(SEEDS)) + jit, r2y, color="#1f77b4", s=40)
ax.scatter(np.ones(len(SEEDS)) + jit, r2q, color="#ff7f0e", s=40)
for k, v in enumerate([r2y, r2q]):
    ax.hlines(np.median(v), k - 0.25, k + 0.25, color="k", lw=2)
ax.axhline(0, color="0.5", lw=1, ls=":")
ax.set_xticks([0, 1], ["CO$_2$ uptake GP", "Q$_{st}$ GP"]); ax.set_xlim(-0.6, 1.6)
ax.set_ylabel("R$^2$ on the 4,850 unqueried MOFs")
ax = axes[1]
ax.scatter(np.zeros(len(SEEDS)) + jit, np.array(base) * 100, color="0.5", s=40)
ax.scatter(np.ones(len(SEEDS)) + jit, np.array(hit50) * 100, color="#1f77b4", s=40)
for k, v in enumerate([base, hit50]):
    ax.hlines(np.median(v) * 100, k - 0.25, k + 0.25, color="k", lw=2)
ax.set_xticks([0, 1], ["All unqueried MOFs", "Uptake GP's top 50"]); ax.set_xlim(-0.6, 1.6)
ax.set_ylabel(f"MOFs with uptake ≥ {GOOD} mmol/g (%)"); ax.set_ylim(0, None)
for a, lab in zip(axes, "ab"):
    a.text(-0.1, 1.04, lab, transform=a.transAxes, fontsize=15, fontweight="bold")
save(fig, "A9_gp_inside_campaigns.png")
print(f"in-campaign R2 median: uptake {np.median(r2y):.2f}, Qst {np.median(r2q):.2f}; "
      f"top-50 hit {np.median(hit50):.0%} vs base {np.median(base):.1%}")

# A10: queries to the first hit, every campaign
fig, ax = plt.subplots(figsize=(8, 5))
for k, m in enumerate(["random", "ei", "ei_pof"]):
    v = ps[ps.method == m].n_hit.to_numpy()
    j = np.random.default_rng(k).uniform(-0.15, 0.15, len(v))
    ax.scatter(k + j[v <= B], v[v <= B], color=COL[m], s=40)
    ax.scatter(k + j[v > B], v[v > B], color=COL[m], s=60, marker="x")
    ax.hlines(v.mean(), k - 0.3, k + 0.3, color="k", lw=2)
ax.axhline(B, color="0.5", ls=":", lw=1)
ax.set_xticks([0, 1, 2], [f"{LAB[m]}\nmean {ps[ps.method == m].n_hit.mean():.0f}" for m in ["random", "ei", "ei_pof"]])
ax.set_ylabel("Queries to first top-1% feasible MOF"); ax.set_ylim(0, B + 12)
ax.scatter([], [], marker="x", color="0.3", label="Not found in 150 (counted as 151)")
ax.legend(frameon=False, fontsize=11, loc="upper right")
save(fig, "A10_queries_to_hit.png")
