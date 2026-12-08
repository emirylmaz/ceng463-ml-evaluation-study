"""Build the LaTeX tables of the report directly from results/tables/*.csv and copy
the figures, so that every number in the report matches the notebook outputs.
Run from the report folder:  python make_tables.py"""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
TAB, OUT, FIG = RES / "tables", HERE / "tables", HERE / "figures"
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
for f in (RES / "figures").glob("*.png"):
    shutil.copy(f, FIG / f.name)


def esc(x):
    s = str(x)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("€", r"\euro{}")]:
        s = s.replace(a, b)
    return s


def fmt(v, d):
    if isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)):
        return f"{v:,}".replace(",", "{,}")
    if isinstance(v, float):
        if pd.isna(v):
            return "--"
        return f"{v:,.{d}f}".replace(",", "{,}") if abs(v) >= 1000 else f"{v:.{d}f}"
    return esc(v)


PRETTY = {
    "precision": "Precision", "recall": "Recall", "f1-score": "F1", "support": "Support",
    "builtin": "Built-in", "permutation_mean": "Perm. mean", "permutation_std": "Perm. std",
    "builtin_rank": "Built-in rank", "permutation_rank": "Perm. rank",
    "train mean": "Train mean", "train max": "Train max", "val mean": "Val. mean", "val max": "Val. max",
    "test mean": "Test mean", "test max": "Test max",
    "CV R2": "CV $R^2$", "Val R2": "Val. $R^2$", "Val MAE": "Val. MAE", "Val RMSE": "Val. RMSE",
    "cv_macro_f1": "CV Macro-F1", "f1_drop_50pct_missing": "Drop at 50% missing",
    "fit_plus_predict_s": "Fit + predict (s)", "interpretability_1to5": "Interpretability (1-5)",
    "simplicity_1to5": "Simplicity (1-5)", "learning_rate": "Learning rate", "n_estimators": "Estimators",
    "macro_f1 mean": "Macro-F1 mean", "macro_f1 std": "Macro-F1 std", "accuracy mean": "Accuracy mean",
    "accuracy std": "Accuracy std", "norm_performance": "Performance", "norm_robustness": "Robustness",
    "norm_interpretability": "Interpretability", "norm_cost": "Cost", "norm_simplicity": "Simplicity",
    "weighted_score": "Weighted score", "selected": "Selected", "test_accuracy": "Test accuracy",
    "test_macro_f1": "Test Macro-F1", "test_roc_auc_ovr_macro": "Test ROC-AUC", "val_macro_f1": "Val. Macro-F1",
    "share_of_weightings_won": "Share of weightings won", "val_accuracy": "Val. accuracy",
    "train_macro_f1": "Train Macro-F1", "fit_time_s": "Fit (s)", "predict_time_s": "Predict (s)",
    "pace": "PAC", "shooting": "SHO", "passing": "PAS", "dribbling": "DRI", "defending": "DEF", "physic": "PHY",
    "n_single": "n single", "n_multi": "n multi", "acc_single": "Acc. single", "acc_multi": "Acc. multi",
    "acc_gap": "Gap", "model": "Model", "players": "Players", "mean_residual": "Mean residual",
    "alpha": "$\\alpha$", "ccp_alpha": "ccp\\_alpha", "criterion": "Criterion", "max_depth": "max\\_depth",
    "min_samples_leaf": "min\\_samples\\_leaf", "mean_test_score": "CV mean", "std_test_score": "CV std",
    "mean_train_score": "Train mean", "weight_factor": "Factor", "new_weight": "New weight", "winner": "Winner",
    "winner_score": "Winner score", "runner_up": "Runner-up", "degree": "Degree", "n_terms": "Terms",
    "train_mae": "Train MAE", "cv_mae": "CV MAE", "cv_mae_std": "CV MAE std",
    "feature_1": "Feature 1", "feature_2": "Feature 2", "pearson_r": "$r$",
    "rf_builtin_rank_1": "Built-in rank 1", "rf_perm_rank_1": "Perm. rank 1", "rf_perm_1": "Perm. 1",
    "rf_builtin_rank_2": "Built-in rank 2", "rf_perm_rank_2": "Perm. rank 2", "rf_perm_2": "Perm. 2",
    "ridge_coef_1": "Ridge 1", "ridge_coef_2": "Ridge 2", "lasso_coef_1": "Lasso 1", "lasso_coef_2": "Lasso 2",
    "entropy": "Entropy", "gini": "Gini", "max_features": "max\\_features",
    "mean_pairwise_agreement": "Pairwise agreement", "mean_single_tree_macro_f1": "Single-tree Macro-F1",
    "forest_val_macro_f1": "Forest Macro-F1", "L3_cv_macro_f1": "CV Macro-F1 (L3)",
    "validation_macro_f1": "Val. Macro-F1", "optimism": "Optimism", "player": "Player", "actual": "Actual",
    "predicted": "Predicted", "residual": "Residual", "age": "Age", "overall": "Overall", "potential": "Potential",
    "pos": "Pos.", "league": "League", "contract": "Contract", "intl rep": "Intl. rep.",
    "model_A": "Model A", "model_B": "Model B", "observed_diff": "Observed diff.", "ci95_low": "95% CI low",
    "ci95_high": "95% CI high", "share_diff_gt_0": "Share $>0$", "resamples": "Resamples",
    "sampling_unit": "Unit", "parameter": "Parameter", "value": "Value", "ratio_threshold": "Ratio threshold",
    "coverage": "Coverage", "accuracy_on_accepted": "Accuracy (accepted)",
    "multi_group_share_abstained": "Multi-group share (abstained)",
}
RAW_HEADERS = {"$\\alpha$", "ccp\\_alpha", "max\\_depth", "min\\_samples\\_leaf", "max\\_features", "$r$",
               "CV $R^2$", "Val. $R^2$", "Share $>0$"}


def head(c):
    p = PRETTY.get(c, c)
    return p if p in RAW_HEADERS else esc(p)


def write(df, name, caption, label, digits=4, colfmt=None, index=False, size=r"\small", note=None):
    if index:
        df = df.reset_index()
    if isinstance(digits, int):
        digits = {c: digits for c in df.columns}
    cols = list(df.columns)
    colfmt = colfmt or ("l" + "r" * (len(cols) - 1))
    lines = [r"\begin{table}[H]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{adjustbox}{max width=\linewidth}", rf"\begin{{tabular}}{{{colfmt}}}", r"\toprule",
             " & ".join(head(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(fmt(r[c], digits.get(c, 4)) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    if note:
        lines.append(rf"\par\smallskip\footnotesize {note}")
    lines.append(r"\end{table}")
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def read(n, **kw):
    return pd.read_csv(TAB / f"{n}.csv", **kw)


# ---------------- Q1 ----------------
a = read("q1_dataset_audit")
write(a.rename(columns={"item": "Item", "value": "Value"}), "q1_dataset_audit",
      "Dataset audit (FIFA 22, classification task).", "tab:q1audit", colfmt="lp{10.5cm}")

ca = read("q1_column_audit", index_col=0)
roles = ca["role"].value_counts().rename_axis("Role").reset_index(name="Columns")
write(roles, "q1_roles", "Role of each of the 110 columns.", "tab:q1roles", digits=0)

sv = read("q1_stratified_vs_random", header=[0, 1], index_col=0)
sv.columns = [f"{a} {b}" for a, b in sv.columns]
write(sv.reset_index().rename(columns={"method": "Method"}), "q1_strat",
      "Largest absolute deviation (percentage points) of a subset's class shares from the full data, over 100 seeds.",
      "tab:q1strat", digits=3)

lk = read("q1_leakage_ablation")
piv = lk.pivot(index="procedure", columns="model", values="cv_macro_f1").loc[
    ["valid", "L1 (invalid)", "L2 (invalid)", "L3 (invalid)", "L3 (valid)"], ["LogReg", "k-NN", "DecisionTree"]]
dl = lk.pivot(index="procedure", columns="model", values="delta_vs_valid").loc[piv.index, piv.columns]
desc = lk.drop_duplicates("procedure").set_index("procedure")["description"]
tab = pd.DataFrame({"Procedure": piv.index, "Description": [desc[p] for p in piv.index]})
for m in piv.columns:
    tab[m] = [f"{v:.4f} ({round(d, 4) + 0.0:+.4f})" if p != "valid" else f"{v:.4f}" for p, v, d in zip(piv.index, piv[m], dl[m])]
write(tab, "q1_leakage", "Leakage demonstration: 5-fold CV Macro-F1 on the training set (difference to the valid pipeline in brackets).",
      "tab:q1leak", colfmt="llrrr", size=r"\footnotesize")
write(read("q1_leakage_L3_optimism"), "q1_l3", "L3: CV score after oversampling before the split vs. validation score of the same model.",
      "tab:q1l3")

# ---------------- Q2 ----------------
cvs = []
for m in ["LogReg", "GaussianNB", "k-NN"]:
    d = read(f"q2_cv_{m}", keep_default_na=False).iloc[0]
    params = ", ".join(f"{c.replace('param_model__', '').replace('param_', '')}={d[c]}" for c in d.index if c.startswith("param_"))
    cvs.append({"Model": m, "Selected setting": params, "CV Macro-F1": d["mean_test_score"], "CV std": d["std_test_score"]})
write(pd.DataFrame(cvs), "q2_selected", "Hyperparameters selected by 5-fold CV Macro-F1 (training set).", "tab:q2sel",
      colfmt="llrr", size=r"\footnotesize")
vm = read("q2_validation_metrics").rename(columns={"model": "Model", "accuracy": "Accuracy", "macro_f1": "Macro-F1",
                                                   "roc_auc_ovr_macro": "ROC-AUC (OvR macro)", "predict_time_s": "Predict time (s)"})
write(vm, "q2_val", "Validation performance of the tuned classifiers.", "tab:q2val")
pc = read("q2_per_class")
pp = pc.pivot(index="model", columns="class", values="f1")[["GK", "DEF", "MID", "FWD"]].loc[["Dummy", "LogReg", "GaussianNB", "k-NN"]]
pr = pc.pivot(index="model", columns="class", values="recall")[["GK", "DEF", "MID", "FWD"]].loc[pp.index]
pcl = pd.DataFrame({"Model": pp.index})
for g in ["GK", "DEF", "MID", "FWD"]:
    pcl[f"{g} F1"] = pp[g].values
for g in ["GK", "DEF", "MID", "FWD"]:
    pcl[f"{g} rec."] = pr[g].values
write(pcl, "q2_perclass", "Per-class F1 and recall on the validation set.", "tab:q2pc", digits=3, size=r"\footnotesize")
im = read("q2_imbalance_intervention").rename(columns={"model": "Model", "variant": "Variant", "accuracy": "Accuracy", "macro_f1": "Macro-F1"})
im.columns = [c.replace("recall_", "Recall ") for c in im.columns]
write(im, "q2_imb", "Class-imbalance interventions (training data only), validation set.", "tab:q2imb", digits=3,
      colfmt="llrrrrrr", size=r"\footnotesize")
ep = read("q2_error_pairs").rename(columns={"true": "True", "pred": "Predicted", "count": "Count"})
write(ep, "q2_pairs", "Confusion pairs of the finalized candidate (Logistic Regression) on the validation set.", "tab:q2pairs", digits=0)
ex = read("q2_error_examples", index_col=0)
ex = ex.rename(columns={"short_name": "Player", "player_positions": "Listed positions", "true": "True", "pred": "Pred.",
                        "p_pred": "p", "p1_p2_ratio": "p1/p2", "multi_group": "Multi"})
write(ex, "q2_examples", "Twelve misclassified validation players (three from each of the four most frequent confusion pairs).",
      "tab:q2ex", digits={"p": 2, "p1/p2": 2, "pace": 0, "shooting": 0, "passing": 0, "dribbling": 0, "defending": 0, "physic": 0},
      colfmt="llllrrlrrrrrr", size=r"\scriptsize")
aw = read("q2_ambiguity_within_position").rename(columns={"primary": "Primary position"})
write(aw, "q2_ambig", "Validation accuracy of single-group vs. multi-group players within the same primary position (both groups $\\geq 20$ players).",
      "tab:q2amb", digits={"n_single": 0, "n_multi": 0, "acc_single": 3, "acc_multi": 3, "acc_gap": 3})
ab = read("q2_abstention")
write(ab, "q2_abst", "Abstention by the ratio of the two largest class probabilities (validation set).", "tab:q2abst", digits=3)

# ---------------- Q3 ----------------
cvc = read("q3_cv_comparison")
vmt = read("q3_validation_metrics", index_col=0)
cvc["key"] = cvc["model"] + " (" + cvc["target"] + ")"
t3 = pd.DataFrame({"Model": cvc["model"], "Target": cvc["target"], "CV MAE": cvc["cv_mae"].round(0).astype(int),
                   "CV RMSE": cvc["cv_rmse"].round(0).astype(int), "CV R2": cvc["cv_r2"],
                   "Val MAE": vmt.loc[cvc["key"], "MAE"].round(0).astype(int).values,
                   "Val RMSE": vmt.loc[cvc["key"], "RMSE"].round(0).astype(int).values,
                   "Val R2": vmt.loc[cvc["key"], "R2"].values})
write(t3, "q3_models", "Regression models: 5-fold CV on the training set and validation results (errors in euros), sorted by CV MAE.",
      "tab:q3models", digits=3, colfmt="llrrrrrr", size=r"\footnotesize")
al = read("q3_alpha_cv")
best = al.loc[al.groupby(["model", "log_target"])["cv_mae"].idxmin()]
best = pd.DataFrame({"Model": best["model"], "Target": best["log_target"].map({True: "log1p", False: "raw"}),
                     "Selected alpha": best["alpha"].map(lambda v: f"{v:.4g}"), "CV MAE": best["cv_mae"].round(0).astype(int)})
write(best, "q3_alpha", "Regularization strength selected by 5-fold CV MAE.", "tab:q3alpha")
sp = read("q3_sparsity").rename(columns={"alpha": "alpha", "lasso_nonzero_coefficients": "Lasso non-zero", "ridge_nonzero_coefficients": "Ridge non-zero"})
sp["alpha"] = sp["alpha"].map(lambda v: f"{v:.3g}")
write(sp, "q3_sparsity", "Non-zero coefficients (out of 132) along the regularization path, log1p target.", "tab:q3sparse", digits=0)
cp = read("q3_correlated_pair_coefficients")
write(cp, "q3_pairs", "Five most correlated numeric pairs: coefficients at the CV-selected alpha (log1p target, standardized features).",
      "tab:q3pairs", digits=3, colfmt="llrrrrr", size=r"\scriptsize")
pl = read("q3_polynomial_complexity")
pl = pl.assign(train_mae=pl["train_mae"].round(0).astype(int), cv_mae=pl["cv_mae"].round(0).astype(int), cv_mae_std=pl["cv_mae_std"].round(0).astype(int))
write(pl, "q3_poly", "Complexity curve: OLS on polynomial terms of overall, potential and age (log1p target), MAE in euros.", "tab:q3poly", digits=0)
lr = read("q3_largest_residuals", index_col=0)
for c in ["actual", "predicted", "residual"]:
    lr[c] = lr[c].round(0).astype(int)
lr = lr.rename(columns={"club_contract_valid_until": "contract", "international_reputation": "intl rep", "position_group": "pos", "league_name": "league"})
lr["contract"] = lr["contract"].astype(int).astype(str)
write(lr, "q3_resid", "Five largest validation residuals (actual $-$ predicted, euros) for each plotted model.", "tab:q3resid",
      digits=0, colfmt="llrrrrrrlllr", size=r"\scriptsize")
bb = read("q3_residuals_by_value_band", index_col=0).reset_index()
bb["MAE"] = bb["MAE"].round(0).astype(int); bb["mean_residual"] = bb["mean_residual"].round(0).astype(int)
write(bb.rename(columns={"band": "Value band"}), "q3_band", "Validation error by market-value band (euros).", "tab:q3band", digits=0)

# ---------------- Q4 ----------------
cmpq4 = read("q4_comparison").rename(columns={"model": "Model"})
write(cmpq4, "q4_comp", "Tree models and the Logistic Regression reference on the validation set (times in seconds).", "tab:q4comp",
      digits={"val_macro_f1": 4, "val_accuracy": 4, "train_macro_f1": 4, "fit_time_s": 2, "predict_time_s": 3}, size=r"\footnotesize")
cr = read("q4_dt_criterion_by_depth").rename(columns={"param_model__max_depth": "max_depth"})
write(cr, "q4_crit", "Decision tree: best 5-fold CV Macro-F1 per criterion and depth.", "tab:q4crit")
dt = read("q4_dt_grid").head(5)
dt.columns = [c.replace("param_model__", "") for c in dt.columns]
write(dt, "q4_dtgrid", "Decision tree: five best settings by 5-fold CV Macro-F1.", "tab:q4dt", size=r"\footnotesize")
rs = read("q4_rf_sweeps")
write(rs, "q4_rf", "Random Forest: one parameter varied at a time (others at n\\_estimators=100, max\\_depth=None, max\\_features=sqrt).",
      "tab:q4rf", size=r"\footnotesize")
ag = read("q4_rf_tree_agreement")
write(ag, "q4_agree", "Random Forest diversity: mean pairwise agreement of 50 trees on the validation set, by max\\_features.", "tab:q4agree")
bo = []
for n, f in [("AdaBoost", "q4_adaboost_cv"), ("Gradient Boosting", "q4_gb_cv")]:
    d = read(f).sort_values("cv_macro_f1", ascending=False).iloc[0]
    bo.append({"Model": n, "learning_rate": d["learning_rate"], "n_estimators": int(d["n_estimators"]),
               "CV Macro-F1": d["cv_macro_f1"], "CV std": d["cv_std"]})
write(pd.DataFrame(bo), "q4_boost", "Boosting: setting selected by 5-fold CV Macro-F1.", "tab:q4boost",
      digits={"learning_rate": 2, "CV Macro-F1": 4, "CV std": 4})
for n, f in [("rf", "q4_importance_random_forest"), ("gb", "q4_importance_gradient_boosting")]:
    t = read(f, index_col=0).sort_values("builtin", ascending=False).head(10).reset_index().rename(columns={"index": "feature"})
    t.columns = ["Feature"] + list(t.columns[1:])
    write(t, f"q4_imp_{n}", f"{'Random Forest' if n == 'rf' else 'Gradient Boosting'}: top 10 features by built-in importance, with permutation importance on the validation set.",
          f"tab:q4imp{n}", digits={"builtin": 4, "permutation_mean": 4, "permutation_std": 4, "builtin_rank": 0, "permutation_rank": 0},
          size=r"\footnotesize")
cpi = read("q4_correlated_pairs_importance").head(8)
write(cpi, "q4_corrimp", "Highly correlated feature pairs and their Random Forest importance ranks (built-in vs. permutation).",
      "tab:q4corrimp", digits=3, colfmt="llrrrrrrr", size=r"\scriptsize")

# ---------------- Q5 ----------------
cs = read("q5_cv_summary", header=[0, 1], index_col=0)
cs.columns = [f"{a} {b}" for a, b in cs.columns]
write(cs.reset_index().rename(columns={"model": "Model"}), "q5_cv", "Finalized candidates: 5-fold CV on the training set (identical folds).", "tab:q5cv")
rb = read("q5_robustness_summary", header=[0, 1], index_col=0)
rb = rb[[c for c in rb.columns if c[0] == "mean"]]
rb.columns = [f"{float(b) * 100:.0f}% missing" for _, b in rb.columns]
write(rb.reset_index().rename(columns={"model": "Model"}), "q5_robust",
      "Validation Macro-F1 with a share of numeric values set to missing (mean of five masks).", "tab:q5robust", digits=4)
write(read("q5_bootstrap"), "q5_boot", "Paired bootstrap of the Macro-F1 difference on out-of-fold predictions.", "tab:q5boot",
      digits={"observed_diff": 4, "ci95_low": 4, "ci95_high": 4, "share_diff_gt_0": 3, "resamples": 0}, size=r"\footnotesize")
st = read("q5_selection_table", index_col=0).reset_index().rename(columns={"index": "Model"})
raw_cols = ["Model", "cv_macro_f1", "f1_drop_50pct_missing", "fit_plus_predict_s", "interpretability_1to5", "simplicity_1to5"]
write(st[raw_cols], "q5_sel_raw", "Multi-criteria table: raw measures.", "tab:q5selraw",
      digits={"cv_macro_f1": 4, "f1_drop_50pct_missing": 4, "fit_plus_predict_s": 2, "interpretability_1to5": 0, "simplicity_1to5": 0},
      size=r"\footnotesize")
write(st[["Model"] + [c for c in st.columns if c.startswith("norm_")] + ["weighted_score"]], "q5_sel_norm",
      "Multi-criteria table: normalized scores (0--1, higher is better) and weighted score.", "tab:q5selnorm", digits=3, size=r"\footnotesize")
oat = read("q5_sensitivity_one_at_a_time")
write(oat, "q5_oat", "Sensitivity: each weight removed, halved, doubled or tripled (then renormalized).", "tab:q5oat",
      digits={"weight_factor": 1, "new_weight": 3, "winner_score": 3}, size=r"\footnotesize")
rw = read("q5_sensitivity_random_weights", index_col=0).reset_index().rename(columns={"index": "Model"})
write(rw, "q5_rand", "Share of 5,000 random weight vectors (Dirichlet(1,...,1)) won by each candidate.", "tab:q5rand")
tr = read("q5_test_results").rename(columns={"model": "Model"})
write(tr, "q5_test", "One-time evaluation of the frozen candidates on the test set (3,848 players).", "tab:q5test", size=r"\footnotesize")
tp = read("q5_test_per_class_selected", index_col=0).reset_index().rename(columns={"index": "Class"})
write(tp, "q5_testpc", "Selected model on the test set: per-class results.", "tab:q5testpc",
      digits={"precision": 4, "recall": 4, "f1-score": 4, "support": 0})
print("tables:", len(list(OUT.glob('*.tex'))), "figures:", len(list(FIG.glob('*.png'))))
