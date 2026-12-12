# Decisions (choice → alternative → why)

| # | Choice | Alternative | Why |
|---|---|---|---|
| 1 | Oracle = Boyd et al. 2019 GCMC screening library (324,426 hypothetical MOFs) | Keskin CoRE-MOF set (3,816), amine set ccs-98 (98) | Public CSV with target, constraint and geometry in one table; ccs-98 too small for a 150-query campaign |
| 2 | Pool = 5,000 MOFs, random subsample (seed 0) after dropping NaN and failed geometry (-1) | Full 321,781 | Exact GP over 321k candidates per step is too slow on a laptop; 5,000 ≥ 1,500 keeps the 150-query budget |
| 3 | Target = binary CO2 uptake at 0.15 bar CO2 / 0.85 bar N2, 298 K | Pure-CO2 uptake, working capacity | Mixture uptake is what flue gas actually gives; working capacity correlates 0.95 (Spearman) with it anyway |
| 4 | Constraint = Q_st(CO2, binary) ≤ 7 kcal/mol | CO2/N2 selectivity ≥ 20 | Selectivity correlates 0.85 with uptake, so that constraint barely binds (best overall MOF already feasible). Q_st cuts the best feasible uptake from ~4.6 to ~3.7 mmol/g: a real trade-off (strong binding = costly regeneration) |
| 5 | Hit = feasible MOF in top 1% of feasible uptake | Top 0.1 %, fixed value | Top 1% gives K ≈ 47 targets in 5,000: random needs ~105 queries on average, so a hit is reachable but not trivial within 150 |
| 6 | Features = 8 geometric descriptors (volume, weight, surface area, void fraction, void volume, 3 pore diameters), standardized over pool inputs | One-hot topology / metal / linkers; structure graph | Continuous, available for every MOF, cheap; standardizing uses inputs only, no labels |
| 7 | Surrogate = GP, Matern ν=5/2 with ARD length scales + white noise, normalize_y; hyperparameters refit by max marginal likelihood every step (1 restart) | RBF kernel; fixed hyperparameters | Matern 5/2 is the standard BO default for rougher-than-RBF functions; ARD lets irrelevant descriptors switch off; white noise absorbs GCMC error bars |
| 8 | Methods = random, EI (ignores constraint), EI × PoF (second GP on Q_st) | UCB, Thompson | EI alone vs EI × PoF isolates the value of modelling the constraint; random is the required baseline |
| 9 | Exploration: EI's σ term; PoF uses the constraint GP's predictive σ. No extra β | UCB β=2 | Keeps one tunable-free acquisition; exploration enters through σ |
| 10 | If no feasible point observed yet, EI × PoF picks max PoF | Ignore | Standard rule: find a feasible point before improving it |
| 11 | 10 random starts, same per seed across methods | Sobol in feature space | Pool is discrete; random starts from the pool are unbiased and identical across methods, so differences come from the acquisition only |
| 12 | 20 seeds, report mean ± std; censored campaigns (no hit in 150) counted as 151 | Median only | Required by checklist; counting misses as 151 underestimates the cost of failure, so AF is conservative for the method that fails more |
