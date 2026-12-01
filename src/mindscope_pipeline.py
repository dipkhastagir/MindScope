#  MindScope: Leakage-Free, Explainable Screening of Mental Health     
#  Severity from Lifestyle and Behavioural Indicators                  

import os
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import lightgbm as lgb
import xgboost as xgb
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef, brier_score_loss,
    cohen_kappa_score, mean_absolute_error, roc_curve, precision_recall_curve, confusion_matrix,
)

warnings.filterwarnings("ignore")

SEED = 42
ROOT = Path(__file__).resolve().parents[1]  # repository root
DATA_PATH = ROOT / "data" / "mental_health_dataset.csv"
OUT_DIR = ROOT / "results"
FIG_DIR = os.path.join(OUT_DIR, "figures")
TAB_DIR = os.path.join(OUT_DIR, "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

np.random.seed(SEED)
sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 110,
})

SEVERITY_ORDER = ["Minimal", "Mild", "Moderate", "Severe"]
LEAKAGE_COLS = ["anxiety_score_gad7", "depression_score_phq9"]
PRETTY = {
    "age": "Age", "sleep_hours": "Sleep (h/day)", "exercise_hours_per_week": "Exercise (h/week)",
    "screen_time_hours": "Screen time (h/day)", "social_interaction_score_0_10": "Social interaction",
    "caffeine_cups_per_day": "Caffeine (cups/day)", "stress_level_1_10": "Stress level",
    "mood_rating_1_10": "Mood rating", "family_history": "Family history", "in_therapy": "In therapy",
    "on_medication": "On medication", "gender": "Gender", "occupation": "Occupation",
    "sleep_deficit": "Sleep deficit", "screen_sleep_ratio": "Screen/Sleep ratio",
    "mood_stress_gap": "Mood-Stress gap", "activity_social_index": "Activity x Social",
    "treatment_any": "Any treatment",
}


def banner(title):
    print(f"\n{'═' * 72}\n  {title}\n{'═' * 72}")


def pretty(name):
    for key, val in PRETTY.items():
        if name == key:
            return val
    for prefix in ("gender_", "occupation_"):
        if name.startswith(prefix):
            return f"{PRETTY[prefix[:-1]]}: {name[len(prefix):]}"
    return name


def save_table(df, name):
    df.to_csv(os.path.join(TAB_DIR, f"{name}.csv"), index=True)
    print(df.round(4).to_string())


def save_fig(fig, name):
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"))
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"))
    plt.close(fig)


def holm(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    adj = np.empty_like(p, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj



#  1. Data Loading and Integrity Check                                 

banner("1. DATA LOADING AND INTEGRITY CHECK")

raw = pd.read_csv(DATA_PATH)
raw["condition_severity"] = pd.Categorical(raw["condition_severity"], categories=SEVERITY_ORDER, ordered=True)

summary = pd.DataFrame({
    "Records": [len(raw)], "Attributes": [raw.shape[1]],
    "Missing values": [int(raw.isna().sum().sum())],
    "Duplicate records": [int(raw.drop(columns="participant_id").duplicated().sum())],
}, index=["Dataset"])
save_table(summary, "Table1_dataset_summary")

class_dist = raw["condition_severity"].value_counts().reindex(SEVERITY_ORDER).to_frame("Count")
class_dist["Percent"] = 100 * class_dist["Count"] / len(raw)
save_table(class_dist, "Table2_class_distribution")

fig, ax = plt.subplots(figsize=(5, 3.2))
bars = ax.bar(SEVERITY_ORDER, class_dist["Count"], color=sns.color_palette("crest", 4), edgecolor="black", linewidth=0.6)
for b, pct in zip(bars, class_dist["Percent"]):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{pct:.1f}%", ha="center", va="bottom", fontsize=9)
ax.set_xlabel("Condition severity")
ax.set_ylabel("Participants")
ax.set_title("Distribution of Condition Severity")
save_fig(fig, "Fig1_class_distribution")



#  2. Target Leakage Audit                                             

banner("2. TARGET LEAKAGE AUDIT")


def encode(df):
    out = df.copy()
    for col in ["family_history", "in_therapy", "on_medication"]:
        out[col] = (out[col] == "Yes").astype(int)
    return pd.get_dummies(out, columns=["gender", "occupation"], drop_first=True, dtype=float)


y_audit = raw["condition_severity"].cat.codes
audit_full = encode(raw.drop(columns=["participant_id", "condition_severity"]))
audit_sets = {
    "Clinical scores only (GAD-7 + PHQ-9)": audit_full[LEAKAGE_COLS],
    "All features (incl. GAD-7 + PHQ-9)": audit_full,
    "Lifestyle features only (leakage-free)": audit_full.drop(columns=LEAKAGE_COLS),
}
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
audit_rows = []
for name, Xa in audit_sets.items():
    s = cross_val_score(HistGradientBoostingClassifier(random_state=SEED), Xa, y_audit, cv=cv5, scoring="accuracy")
    audit_rows.append({"Feature set": name, "CV accuracy (mean)": s.mean(), "CV accuracy (SD)": s.std()})
audit = pd.DataFrame(audit_rows).set_index("Feature set")
save_table(audit, "Table3_leakage_audit")

fig, ax = plt.subplots(figsize=(6, 2.6))
colors = ["#c0392b", "#e67e22", "#27ae60"]
ax.barh(audit.index, audit["CV accuracy (mean)"], xerr=audit["CV accuracy (SD)"], color=colors, edgecolor="black", linewidth=0.6)
ax.axvline(class_dist["Percent"].max() / 100, ls="--", c="gray", lw=1, label="Majority-class baseline")
for i, v in enumerate(audit["CV accuracy (mean)"]):
    ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlim(0, 1.12)
ax.set_xlabel("5-fold CV accuracy (4-class)")
ax.set_title("Leakage Audit: Severity Is Deterministic Given GAD-7 and PHQ-9")
ax.legend(loc="lower right", fontsize=8)
ax.invert_yaxis()
save_fig(fig, "Fig2_leakage_audit")

data = raw.drop(columns=["participant_id"] + LEAKAGE_COLS)
print(f"\nRemoved leakage columns: {LEAKAGE_COLS}")



#  3. Statistical Hypothesis Testing                                   

banner("3. STATISTICAL HYPOTHESIS TESTING")

numeric_cols = ["age", "sleep_hours", "exercise_hours_per_week", "screen_time_hours",
                "social_interaction_score_0_10", "caffeine_cups_per_day", "stress_level_1_10", "mood_rating_1_10"]
categorical_cols = ["gender", "occupation", "family_history", "in_therapy", "on_medication"]
sev_codes = data["condition_severity"].cat.codes
n, k = len(data), len(SEVERITY_ORDER)

rows = []
for col in numeric_cols:
    groups = [data.loc[data["condition_severity"] == s, col] for s in SEVERITY_ORDER]
    H, p = stats.kruskal(*groups)
    rho, _ = stats.spearmanr(data[col], sev_codes)
    rows.append({"Variable": pretty(col), "Test": "Kruskal-Wallis", "Statistic": H, "p-value": p,
                 "Effect size": max((H - k + 1) / (n - k), 0), "Effect measure": "epsilon^2", "Spearman rho": rho})
for col in categorical_cols:
    table = pd.crosstab(data[col], data["condition_severity"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    rows.append({"Variable": pretty(col), "Test": f"Chi-square (df={dof})", "Statistic": chi2, "p-value": p,
                 "Effect size": v, "Effect measure": "Cramer's V", "Spearman rho": np.nan})
hyp = pd.DataFrame(rows)
hyp["p-value (Holm)"] = holm(hyp["p-value"])
hyp["Significant (alpha=0.05)"] = np.where(hyp["p-value (Holm)"] < 0.05, "Yes", "No")
hyp = hyp.sort_values("Effect size", ascending=False).set_index("Variable")
save_table(hyp, "Table4_hypothesis_tests")

fig, ax = plt.subplots(figsize=(6, 3.8))
pal = ["#2471a3" if s == "Yes" else "#bdc3c7" for s in hyp["Significant (alpha=0.05)"]]
ax.barh(hyp.index, hyp["Effect size"], color=pal, edgecolor="black", linewidth=0.5)
ax.invert_yaxis()
ax.set_xlabel("Effect size (epsilon² for numeric, Cramér's V for categorical)")
ax.set_title("Association of Each Indicator with Condition Severity")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#2471a3"), plt.Rectangle((0, 0), 1, 1, fc="#bdc3c7")],
          labels=["Significant (Holm p < 0.05)", "Not significant"], fontsize=8, loc="lower right")
save_fig(fig, "Fig3_effect_sizes")

fig, axes = plt.subplots(1, 4, figsize=(11, 3))
for ax, col in zip(axes, ["stress_level_1_10", "mood_rating_1_10", "sleep_hours", "social_interaction_score_0_10"]):
    sns.boxplot(data=data, x="condition_severity", y=col, order=SEVERITY_ORDER, palette="crest", ax=ax, fliersize=0.5, linewidth=0.8)
    ax.set_xlabel("")
    ax.set_ylabel(pretty(col))
    ax.tick_params(axis="x", rotation=30)
fig.suptitle("Key Indicators Across Severity Levels", y=1.02)
fig.tight_layout()
save_fig(fig, "Fig4_key_indicators_boxplots")

corr = data[numeric_cols].assign(Severity=sev_codes).corr(method="spearman")
corr.index = corr.columns = [pretty(c) for c in corr.columns]
fig, ax = plt.subplots(figsize=(6.5, 5.5))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            linewidths=0.5, annot_kws={"size": 7}, cbar_kws={"shrink": 0.75}, ax=ax)
ax.set_title("Spearman Correlation Matrix")
save_fig(fig, "Fig5_correlation_heatmap")



#  4. Feature Engineering and Train/Test Split                         

banner("4. FEATURE ENGINEERING AND TRAIN/TEST SPLIT")


def engineer(df):
    out = df.copy()
    out["sleep_deficit"] = np.clip(7.0 - out["sleep_hours"], 0, None)
    out["screen_sleep_ratio"] = out["screen_time_hours"] / out["sleep_hours"].clip(lower=1)
    out["mood_stress_gap"] = out["mood_rating_1_10"] - out["stress_level_1_10"]
    out["activity_social_index"] = out["exercise_hours_per_week"] * out["social_interaction_score_0_10"]
    out["treatment_any"] = ((out["in_therapy"] == "Yes") | (out["on_medication"] == "Yes")).astype(int)
    return encode(out)


X = engineer(data.drop(columns=["condition_severity"]))
y_multi = data["condition_severity"].cat.codes.to_numpy()
y_bin = (y_multi >= 2).astype(int)
feature_names = X.columns.tolist()

X_train, X_test, ym_train, ym_test = train_test_split(X, y_multi, test_size=0.2, stratify=y_multi, random_state=SEED)
yb_train, yb_test = (ym_train >= 2).astype(int), (ym_test >= 2).astype(int)
print(f"Features: {len(feature_names)} | Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Binary target (Moderate/Severe = high risk): train prevalence {yb_train.mean():.3f}, test prevalence {yb_test.mean():.3f}")



#  5. Model Zoo                                                        

def model_zoo(objective):
    lgb_params = dict(n_estimators=600, learning_rate=0.02, num_leaves=15, min_child_samples=40,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                      random_state=SEED, verbose=-1)
    xgb_params = dict(n_estimators=600, learning_rate=0.02, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      min_child_weight=5, reg_lambda=1.0, random_state=SEED, tree_method="hist", n_jobs=-1)
    if objective == "multi":
        xgb_params["objective"] = "multi:softprob"
    zoo = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt", n_jobs=-1, random_state=SEED),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt", n_jobs=-1, random_state=SEED),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                                             max_iter=300, random_state=SEED)),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
                                                                 l2_regularization=1.0, random_state=SEED),
        "LightGBM": lgb.LGBMClassifier(**lgb_params),
        "XGBoost": xgb.XGBClassifier(**xgb_params),
    }
    zoo["Soft-Voting Ensemble (LR+LGBM+XGB)"] = VotingClassifier(
        estimators=[("lr", clone(zoo["Logistic Regression"])), ("lgbm", clone(zoo["LightGBM"])), ("xgb", clone(zoo["XGBoost"]))],
        voting="soft")
    return zoo


def binary_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return {
        "Accuracy": accuracy_score(y, pred), "Balanced Acc": balanced_accuracy_score(y, pred),
        "Precision": precision_score(y, pred), "Recall": recall_score(y, pred),
        "Specificity": recall_score(1 - y, 1 - pred), "F1": f1_score(y, pred),
        "ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
        "MCC": matthews_corrcoef(y, pred), "Brier": brier_score_loss(y, p),
    }


def bootstrap_ci(y, p, metric_fn, n_boot=1000):
    rng = np.random.default_rng(SEED)
    idx_all = np.arange(len(y))
    samples = []
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        samples.append(metric_fn(y[idx], p[idx]))
    samples = pd.DataFrame(samples)
    return samples.quantile(0.025), samples.quantile(0.975)



#  6. Task A: High-Risk Screening (Moderate/Severe vs Minimal/Mild)    

banner("6. TASK A: BINARY HIGH-RISK SCREENING")

zoo_bin = model_zoo("binary")
cv_rows, fold_auc, oof = [], {}, {}
for name, model in zoo_bin.items():
    oof_p = np.zeros(len(X_train))
    aucs, accs, f1s = [], [], []
    for tr, va in cv5.split(X_train, yb_train):
        m = clone(model).fit(X_train.iloc[tr], yb_train[tr])
        p = m.predict_proba(X_train.iloc[va])[:, 1]
        oof_p[va] = p
        aucs.append(roc_auc_score(yb_train[va], p))
        accs.append(accuracy_score(yb_train[va], (p >= 0.5).astype(int)))
        f1s.append(f1_score(yb_train[va], (p >= 0.5).astype(int)))
    oof[name], fold_auc[name] = oof_p, aucs
    cv_rows.append({"Model": name, "CV ROC-AUC": np.mean(aucs), "AUC SD": np.std(aucs),
                    "CV Accuracy": np.mean(accs), "Acc SD": np.std(accs), "CV F1": np.mean(f1s), "F1 SD": np.std(f1s)})
    print(f"  {name:<36s} AUC {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
cv_bin = pd.DataFrame(cv_rows).set_index("Model").sort_values("CV ROC-AUC", ascending=False)
save_table(cv_bin, "Table5_taskA_cross_validation")

fried_stat, fried_p = stats.friedmanchisquare(*fold_auc.values())
best_name = cv_bin.index[0]
print(f"\nFriedman test across models (fold AUCs): chi2 = {fried_stat:.3f}, p = {fried_p:.3e}")
print(f"Selected model: {best_name}")

fpr, tpr, thr = roc_curve(yb_train, oof[best_name])
best_thr = float(thr[np.argmax(tpr - fpr)])
print(f"Decision threshold (Youden J on out-of-fold training predictions): {best_thr:.4f}")

test_rows, test_probs, fitted_bin = [], {}, {}
for name, model in zoo_bin.items():
    m = clone(model).fit(X_train, yb_train)
    fitted_bin[name] = m
    p = m.predict_proba(X_test)[:, 1]
    test_probs[name] = p
    f_tr, t_tr, th_tr = roc_curve(yb_train, oof[name])
    thr_m = float(th_tr[np.argmax(t_tr - f_tr)])
    test_rows.append({"Model": name, "Threshold": thr_m, **binary_metrics(yb_test, p, thr_m)})
test_bin = pd.DataFrame(test_rows).set_index("Model").loc[cv_bin.index]
save_table(test_bin, "Table6_taskA_holdout_test")

best_p = test_probs[best_name]
lo, hi = bootstrap_ci(yb_test, best_p, lambda a, b: binary_metrics(a, b, best_thr))
point = pd.Series(binary_metrics(yb_test, best_p, best_thr))
ci_table = pd.DataFrame({"Estimate": point, "95% CI lower": lo, "95% CI upper": hi})
save_table(ci_table, "Table7_taskA_best_model_bootstrap_CI")

pred_best = (best_p >= best_thr).astype(int)
boot_idx = np.random.default_rng(SEED).integers(0, len(yb_test), (1000, len(yb_test)))
best_boot_auc = np.array([roc_auc_score(yb_test[i], best_p[i]) for i in boot_idx])
sig_rows = []
for name in cv_bin.index.drop(best_name):
    thr_o = test_bin.loc[name, "Threshold"]
    pred_o = (test_probs[name] >= thr_o).astype(int)
    b = int(np.sum((pred_best == yb_test) & (pred_o != yb_test)))
    c = int(np.sum((pred_best != yb_test) & (pred_o == yb_test)))
    p_mc = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    diffs = best_boot_auc - np.array([roc_auc_score(yb_test[i], test_probs[name][i]) for i in boot_idx])
    sig_rows.append({
        "Comparison": f"{best_name} vs {name}", "McNemar b": b, "McNemar c": c, "McNemar p": p_mc,
        "ΔAUC": diffs.mean(), "ΔAUC 95% CI lower": np.quantile(diffs, 0.025), "ΔAUC 95% CI upper": np.quantile(diffs, 0.975),
        "Bootstrap p": min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())),
    })
sig = pd.DataFrame(sig_rows).set_index("Comparison")
save_table(sig, "Table8_taskA_pairwise_significance")
mcnemar_p = float(sig["McNemar p"].min())

palette = dict(zip(cv_bin.index, sns.color_palette("tab10", len(cv_bin))))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for name in cv_bin.index:
    f, t, _ = roc_curve(yb_test, test_probs[name])
    lw = 2.4 if name == best_name else 1.1
    axes[0].plot(f, t, lw=lw, color=palette[name], label=f"{name} (AUC={roc_auc_score(yb_test, test_probs[name]):.3f})")
    pr, rc, _ = precision_recall_curve(yb_test, test_probs[name])
    axes[1].plot(rc, pr, lw=lw, color=palette[name], label=f"{name} (AP={average_precision_score(yb_test, test_probs[name]):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC Curves (Hold-out Test)")
axes[1].axhline(yb_test.mean(), ls="--", c="k", lw=0.8)
axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curves (Hold-out Test)")
for ax in axes:
    ax.legend(fontsize=6.5, loc="lower right" if ax is axes[0] else "lower left")
fig.tight_layout()
save_fig(fig, "Fig6_taskA_roc_pr_curves")

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
cm = confusion_matrix(yb_test, pred_best)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
            xticklabels=["Low risk", "High risk"], yticklabels=["Low risk", "High risk"])
axes[0].set(xlabel="Predicted", ylabel="Actual", title=f"Confusion Matrix: {best_name}")
for name in cv_bin.index[:2]:
    frac, mean_p = calibration_curve(yb_test, test_probs[name], n_bins=10, strategy="quantile")
    axes[1].plot(mean_p, frac, "o-", ms=4, color=palette[name], label=f"{name} (Brier={brier_score_loss(yb_test, test_probs[name]):.3f})")
axes[1].plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect calibration")
axes[1].set(xlabel="Mean predicted probability", ylabel="Observed frequency", title="Calibration Curve")
axes[1].legend(fontsize=7)
fig.tight_layout()
save_fig(fig, "Fig7_taskA_confusion_calibration")



#  7. Task B: Four-Level Ordinal Severity Grading                      

banner("7. TASK B: FOUR-LEVEL ORDINAL SEVERITY GRADING")


class OrdinalCumulativeClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, base_estimator=None):
        self.base_estimator = base_estimator

    def fit(self, X, y):
        self.classes_ = np.sort(np.unique(y))
        self.models_ = [clone(self.base_estimator).fit(X, (y > c).astype(int)) for c in self.classes_[:-1]]
        return self

    def predict_proba(self, X):
        gt = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])
        gt = np.minimum.accumulate(gt, axis=1)
        upper = np.column_stack([np.ones(len(X)), gt])
        lower = np.column_stack([gt, np.zeros(len(X))])
        proba = np.clip(upper - lower, 1e-9, None)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def ordinal_metrics(y, pred):
    return {
        "Accuracy": accuracy_score(y, pred), "Balanced Acc": balanced_accuracy_score(y, pred),
        "Macro-F1": f1_score(y, pred, average="macro"), "Weighted-F1": f1_score(y, pred, average="weighted"),
        "QWK": cohen_kappa_score(y, pred, weights="quadratic"), "MAE (levels)": mean_absolute_error(y, pred),
        "Within-1 Acc": np.mean(np.abs(y - pred) <= 1),
    }


zoo_multi_all = model_zoo("multi")
zoo_multi = {k: zoo_multi_all[k] for k in ["Logistic Regression", "Random Forest", "LightGBM", "XGBoost"]}
zoo_multi["Ordinal Cumulative LightGBM"] = OrdinalCumulativeClassifier(clone(zoo_multi_all["LightGBM"]))

cvm_rows = []
for name, model in zoo_multi.items():
    fold = []
    for tr, va in cv5.split(X_train, ym_train):
        m = clone(model).fit(X_train.iloc[tr], ym_train[tr])
        fold.append(ordinal_metrics(ym_train[va], m.predict(X_train.iloc[va])))
    fold = pd.DataFrame(fold)
    cvm_rows.append({"Model": name, **{f"CV {c}": fold[c].mean() for c in fold}, "QWK SD": fold["QWK"].std()})
    print(f"  {name:<36s} QWK {fold['QWK'].mean():.4f} | Acc {fold['Accuracy'].mean():.4f} | Within-1 {fold['Within-1 Acc'].mean():.4f}")
cv_multi = pd.DataFrame(cvm_rows).set_index("Model").sort_values("CV QWK", ascending=False)
save_table(cv_multi, "Table9_taskB_cross_validation")

test_multi_rows, preds_multi = [], {}
for name, model in zoo_multi.items():
    m = clone(model).fit(X_train, ym_train)
    pred = m.predict(X_test)
    preds_multi[name] = pred
    test_multi_rows.append({"Model": name, **ordinal_metrics(ym_test, pred)})
test_multi = pd.DataFrame(test_multi_rows).set_index("Model").loc[cv_multi.index]
save_table(test_multi, "Table10_taskB_holdout_test")

best_multi = cv_multi.index[0]
lo_m, hi_m = bootstrap_ci(ym_test, preds_multi[best_multi], ordinal_metrics)
ci_multi = pd.DataFrame({"Estimate": pd.Series(ordinal_metrics(ym_test, preds_multi[best_multi])),
                         "95% CI lower": lo_m, "95% CI upper": hi_m})
save_table(ci_multi, "Table11_taskB_best_model_bootstrap_CI")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
cm_m = confusion_matrix(ym_test, preds_multi[best_multi])
sns.heatmap(cm_m, annot=True, fmt="d", cmap="Purples", cbar=False, ax=axes[0], xticklabels=SEVERITY_ORDER, yticklabels=SEVERITY_ORDER)
axes[0].set(xlabel="Predicted", ylabel="Actual", title=f"Counts: {best_multi}")
sns.heatmap(cm_m / cm_m.sum(axis=1, keepdims=True), annot=True, fmt=".2f", cmap="Purples", cbar=False, ax=axes[1],
            xticklabels=SEVERITY_ORDER, yticklabels=SEVERITY_ORDER)
axes[1].set(xlabel="Predicted", ylabel="Actual", title="Row-normalised (Recall per Class)")
fig.tight_layout()
save_fig(fig, "Fig8_taskB_confusion_matrices")



#  8. Explainability: SHAP and Permutation Importance                  

banner("8. EXPLAINABILITY: SHAP AND PERMUTATION IMPORTANCE")

lgbm_bin = fitted_bin["LightGBM"]
X_shap = X_test.sample(n=min(3000, len(X_test)), random_state=SEED)
X_shap_pretty = X_shap.rename(columns=pretty)
explainer = shap.TreeExplainer(lgbm_bin)
sv = explainer.shap_values(X_shap)
sv = sv[1] if isinstance(sv, list) else sv

shap.summary_plot(sv, X_shap_pretty, show=False, max_display=15, plot_size=(7, 5.5))
plt.title("SHAP Summary: Drivers of High-Risk Prediction (LightGBM)")
save_fig(plt.gcf(), "Fig9_shap_beeswarm")

shap_rank = pd.DataFrame({"Feature": [pretty(f) for f in feature_names], "Mean |SHAP|": np.abs(sv).mean(axis=0)})
shap_rank = shap_rank.sort_values("Mean |SHAP|", ascending=False).set_index("Feature")
save_table(shap_rank, "Table12_shap_importance")

perm = permutation_importance(fitted_bin[best_name], X_test, yb_test, scoring="roc_auc", n_repeats=10, random_state=SEED)
perm_df = pd.DataFrame({"Feature": [pretty(f) for f in feature_names], "ΔAUC (mean)": perm.importances_mean,
                        "ΔAUC (SD)": perm.importances_std}).sort_values("ΔAUC (mean)", ascending=False).set_index("Feature")
save_table(perm_df, "Table13_permutation_importance")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
top = shap_rank.head(12)[::-1]
axes[0].barh(top.index, top["Mean |SHAP|"], color="#1f618d", edgecolor="black", linewidth=0.5)
axes[0].set(xlabel="Mean |SHAP value|", title="SHAP Global Importance (LightGBM)")
top_p = perm_df.head(12)[::-1]
axes[1].barh(top_p.index, top_p["ΔAUC (mean)"], xerr=top_p["ΔAUC (SD)"], color="#b03a2e", edgecolor="black", linewidth=0.5)
axes[1].set(xlabel="Drop in ROC-AUC when permuted", title=f"Permutation Importance ({best_name})")
fig.tight_layout()
save_fig(fig, "Fig10_global_importance")

top_feats = [f for f in shap_rank.index[:3]]
inv = {pretty(f): f for f in feature_names}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, feat in zip(axes, top_feats):
    j = feature_names.index(inv[feat])
    ax.scatter(X_shap.iloc[:, j], sv[:, j], s=4, alpha=0.4, c=sv[:, j], cmap="coolwarm")
    ax.axhline(0, c="k", lw=0.6)
    ax.set(xlabel=feat, ylabel="SHAP value", title=f"Dependence: {feat}")
fig.tight_layout()
save_fig(fig, "Fig11_shap_dependence")



#  9. Final Summary                                                    

banner("9. FINAL SUMMARY")

final = {
    "leakage_columns_removed": LEAKAGE_COLS,
    "n_features_used": len(feature_names),
    "taskA_binary_screening": {
        "best_model": best_name, "threshold": round(best_thr, 4),
        "test": {k: round(float(v), 4) for k, v in point.items()},
        "test_95CI": {k: [round(float(lo[k]), 4), round(float(hi[k]), 4)] for k in point.index},
        "friedman_p": float(fried_p), "min_pairwise_mcnemar_p": mcnemar_p,
    },
    "taskB_ordinal_grading": {
        "best_model": best_multi,
        "test": {k: round(float(v), 4) for k, v in ordinal_metrics(ym_test, preds_multi[best_multi]).items()},
    },
    "top5_shap_features": shap_rank.index[:5].tolist(),
}
with open(os.path.join(OUT_DIR, "summary.json"), "w") as fh:
    json.dump(final, fh, indent=2)
print(json.dumps(final, indent=2))
print(f"\nAll tables saved to: {TAB_DIR}\nAll figures saved to: {FIG_DIR} (PNG + PDF, 300 dpi)")
