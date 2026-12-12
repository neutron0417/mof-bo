# Constrained Bayesian optimization for CO2-capture MOFs

Retrospective (pool-based) BO on the hypothetical-MOF screening library of Boyd et al., *Nature* 576, 253 (2019).
Goal: maximize CO2 uptake from flue gas (CO2/N2 = 0.15/0.85, 1 bar, 298 K) among MOFs whose heat of adsorption
Q_st ≤ 7 kcal/mol (cheap regeneration), within 150 queries.

**All commands below are typed in a terminal opened in the `mof-bo` folder**
(e.g. VS Code: File → Open Folder → `mof-bo`, then open the terminal with Ctrl + `).
The prompt should end in `...\mof-bo>`; run from anywhere else and the script paths will not be found.

## 1. Environment
```bash
conda env create -f environment.yml   # creates env "mi"
conda activate mi
```

## 2. Data
Download `screening_data.tar.gz` (55.5 MiB) from Materials Cloud,
DOI 10.24435/materialscloud:2018.0016/v3 (https://archive.materialscloud.org/records/nsp7v-2dk91), then:
```bash
mkdir -p data/raw          # Windows (cmd/PowerShell): mkdir data\raw
tar -xzf screening_data.tar.gz -C data/raw     # gives data/raw/all_MOFs_screening_data.csv (324,426 rows)
```

## 3. Run (in order)
```bash
python scripts/00_prepare_pool.py      # cleans 324,426 -> 321,781 rows, draws 5,000-MOF pool (seed 0)
python tests/test_oracle.py            # pool size + no-peeking checks
python scripts/01_run_campaigns.py 2   # 3 methods x 20 seeds, 2 worker processes (~15-30 min)
python scripts/02_analyze.py           # results/summary.csv, results/headline.txt, figures/*.png
python scripts/03_slide_figures.py     # extra talk figures figures/A*.png (~1 min)
```
`01_run_campaigns.py` skips runs already saved in `results/runs/`; delete that folder to rerun from scratch.

## Layout
| Path | What |
|---|---|
| `config.yaml` | every number that changes results (pool, threshold, budget, seeds, methods) |
| `src/oracle.py` | hides labels; `query()` reveals one candidate |
| `src/bo.py` | GP surrogate (Matern 5/2, ARD) + random / EI / EI × PoF |
| `results/headline.txt` | headline numbers |
| `figures/` | best-so-far, hit fraction, infeasible queries, pool trade-off, per-seed curves |
| `DECISIONS.md` | each choice, the alternative, why |
