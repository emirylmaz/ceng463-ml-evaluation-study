# CENG463 Take-Home Midterm — FIFA 22 player study

- **Classification (Q1, Q2, Q4, Q5):** position group (GK / DEF / MID / FWD) from player attribute ratings and physical profile.
- **Regression (Q3):** player market value (`value_eur`).

Dataset: FIFA 22 complete player dataset (Kaggle, CC0 public domain), `datasets/players_22.csv`.

## Reproduce
```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace q1_data.ipynb
jupyter nbconvert --to notebook --execute --inplace q2_classification.ipynb
jupyter nbconvert --to notebook --execute --inplace q3_regression.ipynb
jupyter nbconvert --to notebook --execute --inplace q4_trees_ensembles.ipynb
jupyter nbconvert --to notebook --execute --inplace q5_selection.ipynb
```
Run the notebooks in this order. `q1_data.ipynb` writes the frozen train/validation/test split to `results/splits.csv`; every later notebook reads it. Random seed: 42 everywhere. Each notebook saves its tables to `results/tables/` and its figures to `results/figures/`.

Approximate run times on the reference environment below: Q1 0.5 min, Q2 1 min, Q3 8 min, Q4 22 min, Q5 5 min.

## Reference environment
Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, matplotlib 3.11.2; Linux x86_64, 2 vCPU (Intel Xeon 2.30 GHz), 7 GB RAM.

## Layout
- `src/common.py` — seed, label mapping, column lists, split, preprocessing pipelines
- `notebooks/` — one notebook per question
- `results/splits.csv` — frozen partition (index → train / val / test)
- `results/tables`, `results/figures` — saved outputs
- `report/` — LaTeX source and compiled PDF
