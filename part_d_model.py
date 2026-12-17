"""Part D: Churn model, leakage check, 16-model CV, imbalance handling, cost threshold, OOF scores."""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CAT_CANDIDATES = ["line", "contract"]
CANDIDATES = NUMERIC_CANDIDATES + CAT_CANDIDATES


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("outputs/subscriber_features.csv")
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    X = pd.get_dummies(df[CANDIDATES], columns=CAT_CANDIDATES, drop_first=True).astype(float)
    y = df["churned"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    # 1. Split and baseline
    lazy_pred = np.zeros_like(y_test)
    split_baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
        "lazy_recall": int(recall_score(y_test, lazy_pred)),
    }

    # 2. Leakage scan
    leak_df = df[NUMERIC_CANDIDATES].copy()
    leak_df["avg_resolution_hours"] = leak_df["avg_resolution_hours"].fillna(
        leak_df["avg_resolution_hours"].median()
    )
    leak_df["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    leak_df["cancellation_reason"] = (
        df["cancellation_reason"].fillna("").astype(str).str.strip() != ""
    ).astype(float)

    scan_rows = []
    for col in leak_df.columns:
        auc = float(roc_auc_score(y, leak_df[col]))
        sf_auc = max(auc, 1.0 - auc)
        scan_rows.append({
            "feature": col,
            "single_feature_auc": round(sf_auc, 4),
            "flagged": bool(sf_auc >= 0.90),
        })
    pd.DataFrame(scan_rows).to_csv("outputs/leakage_scan.csv", index=False)

    X_leaks = X.copy()
    X_leaks["retention_offer_declined"] = leak_df["retention_offer_declined"]
    X_leaks["cancellation_reason_present"] = leak_df["cancellation_reason"]
    Xl_train, Xl_test, _, _ = train_test_split(
        X_leaks, y, test_size=0.2, random_state=42, stratify=y
    )

    leak_cmp = []
    for variant, Xtr, Xte in [("clean", X_train, X_test), ("with_leaks", Xl_train, Xl_test)]:
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(random_state=42, max_iter=1000),
        )
        pipe.fit(Xtr, y_train)
        prob = pipe.predict_proba(Xte)[:, 1]
        coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        max_idx = int(np.argmax(coefs))
        other_coefs = np.delete(coefs, max_idx)
        leak_cmp.append({
            "variant": variant,
            "test_auc": round(float(roc_auc_score(y_test, prob)), 4),
            "largest_abs_coefficient": round(float(coefs[max_idx]), 4),
            "median_abs_other_coefficients": round(float(np.median(other_coefs)), 4),
        })
    pd.DataFrame(leak_cmp).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # 3. 16-model cross-validation comparison
    models = [
        ("lr", LogisticRegression(random_state=42, max_iter=1000)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)),
    ]

    mc_rows = []
    for name, clf in models:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)
        res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        mc_rows.append({
            "model": name,
            "cv_f1_mean": round(float(np.mean(res["test_f1"])), 4),
            "cv_f1_std": round(float(np.std(res["test_f1"], ddof=1)), 4),
            "cv_auc_mean": round(auc_mean, 4),
            "cv_auc_std": round(auc_std, 4),
            "cv_auc_low": round(auc_mean - 2.0 * auc_std, 4),
            "cv_auc_high": round(auc_mean + 2.0 * auc_std, 4),
            "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
            "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
            "fit_seconds_mean": round(float(np.mean(res["fit_time"])), 4),
        })
    pd.DataFrame(mc_rows).to_csv("outputs/model_comparison.csv", index=False)

    # 4. Imbalance handling
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X_tr_s = prep.fit_transform(X_train)
    X_te_s = prep.transform(X_test)

    lr_none = LogisticRegression(random_state=42, max_iter=1000).fit(X_tr_s, y_train)
    lr_bal = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000).fit(X_tr_s, y_train)

    sm = SMOTE(random_state=42)
    X_tr_sm, y_tr_sm = sm.fit_resample(X_tr_s, y_train)
    lr_sm = LogisticRegression(random_state=42, max_iter=1000).fit(X_tr_sm, y_tr_sm)

    split_baseline["smote_train_rows"] = int(len(X_tr_sm))
    split_baseline["smote_train_churners"] = int(y_tr_sm.sum())
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    imb_rows = []
    for strat, clf in [("none", lr_none), ("class_weight_balanced", lr_bal), ("smote", lr_sm)]:
        pred = clf.predict(X_te_s)
        prob = clf.predict_proba(X_te_s)[:, 1]
        imb_rows.append({
            "strategy": strat,
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
        })
    pd.DataFrame(imb_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    # 5. Cost-based threshold
    test_prob = lr_none.predict_proba(X_te_s)[:, 1]
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    t_rows = []
    for thr in thresholds:
        pred = (test_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        net_val = tp * 0.35 * 4800 - (tp + fp) * 500
        t_rows.append({
            "threshold": thr,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "net_value_inr": round(float(net_val), 2),
        })
    t_df = pd.DataFrame(t_rows)
    t_df.to_csv("outputs/threshold_table.csv", index=False)

    best_nv_row = t_df.loc[t_df["net_value_inr"].idxmax()]
    max_f1 = t_df["f1"].max()
    best_f1_row = t_df[t_df["f1"] == max_f1].sort_values("threshold").iloc[0]

    chosen_T = float(best_nv_row["threshold"])
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump({
            "threshold": chosen_T,
            "net_value_inr": float(best_nv_row["net_value_inr"]),
            "f1_optimal_threshold": float(best_f1_row["threshold"]),
            "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
        }, f, indent=2)

    # 6. Coefficients and OOF scores
    coef_rows = [
        {"feature": feat, "coefficient": round(float(c), 4)}
        for feat, c in zip(X.columns, lr_none.coef_[0])
    ]
    pd.DataFrame(coef_rows).to_csv("outputs/lr_coefficients.csv", index=False)

    oof_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=42, max_iter=1000),
    )
    oof_probs = cross_val_predict(oof_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_probs_r = np.round(oof_probs, 4)

    def assign_band(p):
        if p >= chosen_T:
            return "High"
        if p >= chosen_T / 2.0:
            return "Medium"
        return "Low"

    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": oof_probs_r,
        "risk_band": [assign_band(p) for p in oof_probs_r],
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    rows_per_band = {}
    churn_rate_per_band = {}
    for band in ["High", "Medium", "Low"]:
        mask = scores_df["risk_band"] == band
        rows_per_band[band] = int(mask.sum())
        churn_rate_per_band[band] = round(float(y[mask].mean()), 4) if mask.any() else 0.0

    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "oof_roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
            "threshold": chosen_T,
            "rows_per_band": rows_per_band,
            "churn_rate_per_band": churn_rate_per_band,
        }, f, indent=2)
    print("Wrote Part D outputs")


if __name__ == "__main__":
    main()
