"""One retrospective campaign: random, EI, or EI x probability of feasibility."""
import warnings

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def make_gp(n_dim, restarts, seed):
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=np.ones(n_dim), length_scale_bounds=(1e-2, 1e2), nu=2.5)
              + WhiteKernel(1e-2, (1e-6, 1e0)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=restarts, random_state=seed)


def expected_improvement(mu, sd, best):
    sd = np.maximum(sd, 1e-9)
    z = (mu - best) / sd
    return (mu - best) * norm.cdf(z) + sd * norm.pdf(z)


def run_campaign(X, oracle, method, budget, n_start, seed, restarts=1):
    rng = np.random.default_rng(seed)
    n = len(X)
    # identical random starts for every method with the same seed
    starts = rng.choice(n, size=n_start, replace=False)
    ys, cs, feas = [], [], []
    for i in starts:
        y, c, f = oracle.query(i)
        ys.append(y); cs.append(c); feas.append(f)

    order_rng = np.random.default_rng(seed + 10_000)   # random-search order
    random_order = [i for i in order_rng.permutation(n) if i not in set(starts)]
    ptr = 0
    log = []
    while len(oracle.queried) < budget:
        mask = np.ones(n, bool); mask[oracle.queried] = False
        cand = np.flatnonzero(mask)
        q = np.array(oracle.queried)
        info = {}
        if method == "random":
            while random_order[ptr] in oracle.queried:
                ptr += 1
            nxt = random_order[ptr]
        else:
            gp_y = make_gp(X.shape[1], restarts, seed).fit(X[q], np.array(ys))
            mu, sd = gp_y.predict(X[cand], return_std=True)
            f_arr = np.array(feas)
            if method == "ei":
                best = max(ys)
                score = expected_improvement(mu, sd, best)
            elif method == "ei_pof":
                gp_c = make_gp(X.shape[1], restarts, seed).fit(X[q], np.array(cs))
                mc, sc = gp_c.predict(X[cand], return_std=True)
                pof = norm.cdf((oracle._c_max - mc) / np.maximum(sc, 1e-9))
                if f_arr.any():
                    best = np.array(ys)[f_arr].max()
                    score = expected_improvement(mu, sd, best) * pof
                else:                       # no feasible point yet: find one first
                    score = pof
                info["pof_chosen"] = float(pof[np.argmax(score)])
            else:
                raise ValueError(method)
            k = int(np.argmax(score))
            nxt = cand[k]
            info["mu_chosen"] = float(mu[k]); info["sd_chosen"] = float(sd[k])
        y, c, f = oracle.query(nxt)
        ys.append(y); cs.append(c); feas.append(f)
        log.append(info)
    return np.array(oracle.queried), np.array(ys), np.array(cs), np.array(feas)
