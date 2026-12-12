# Project: How many queries does constrained BO need to find a top-1% CO2-capture MOF that is still cheap to regenerate?

- Python: conda env `mi` only; never install outside it.
- Data: raw in `data/raw/` (not in git); the pool is built by `scripts/00_prepare_pool.py`.
- Labels (CO2 uptake, Q_st) stay hidden inside `src/oracle.py`; reveal one only through `Oracle.query()`.
- Budget, seeds, starting points, threshold: `config.yaml` only. Do not hard-code them.
- Budget = 150 queries per campaign, 10 random starts included. 20 seeds. Random baseline on the same pool, budget and seeds.
- Each step: print row counts + one sanity check.
- Never generate synthetic data as a fallback.
- Ask before deleting files.
- Record every design choice in `DECISIONS.md` (choice, alternative, why).
