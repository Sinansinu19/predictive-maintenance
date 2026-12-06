"""Diagnose a vehicle model/dataset that gives (almost) constant predictions.

Edit the three settings below, then run:  python diagnose_vehicle.py
It does NOT retrain or overwrite anything.
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

warnings.filterwarnings("ignore")

CSV_PATH = "data/vehicle_health_dataset.csv"
LABEL_COL = "needs_maintenance"
MODEL_PATH = "models/vehicle/vehicle_failure_model.joblib"
DROP_COLS = ["fault_type"]                # other label-like / id columns to ignore


def load_xy():
    df = pd.read_csv(CSV_PATH)
    y = df[LABEL_COL].astype(int)
    X = df.drop(columns=[LABEL_COL] + [c for c in DROP_COLS if c in df.columns])
    for c in X.select_dtypes(include="object").columns:
        X[c] = X[c].astype("category").cat.codes
    return df, X, y


def section(t):
    print("\n" + "=" * 8, t, "=" * 8)


def main():
    df, X, y = load_xy()

    section("1. DATA BASICS")
    print("rows, columns:", df.shape)
    print("label balance:\n", y.value_counts(normalize=True).round(3).to_string())
    print("missing values per column:\n", X.isna().sum()[X.isna().sum() > 0].to_string() or "none")
    const = [c for c in X.columns if X[c].nunique() <= 1]
    print("CONSTANT columns (carry no information):", const or "none")
    print("\nfeature ranges:\n", X.describe().loc[["min", "50%", "max", "std"]].round(2).T.to_string())

    section("2. IS THERE ANY SIGNAL BETWEEN FEATURES AND LABEL?")
    Xf = X.fillna(X.median())
    mi = pd.Series(mutual_info_classif(Xf, y, random_state=42), index=X.columns).sort_values(ascending=False)
    print("mutual information with label (higher = more useful):\n", mi.round(4).to_string())
    dup = df.drop(columns=[LABEL_COL]).duplicated(keep=False)
    conflict = (df[dup].groupby(list(X.columns), dropna=False)[LABEL_COL].nunique() > 1).sum() if dup.any() else 0
    print("identical feature rows with CONFLICTING labels:", int(conflict))

    section("3. HONEST CROSS-VALIDATED PERFORMANCE (5-fold)")
    clf = HistGradientBoostingClassifier(random_state=42)
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    proba = cross_val_predict(clf, Xf, y, cv=skf, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y, proba)
    print(f"ROC-AUC {auc:.3f} | precision {precision_score(y, pred, zero_division=0):.3f} | "
          f"recall {recall_score(y, pred, zero_division=0):.3f} | F1 {f1_score(y, pred, zero_division=0):.3f}")
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    print(f"confusion matrix  TN={tn} FP={fp} FN={fn} TP={tp}")
    print("predicted-probability spread: min %.3f  mean %.3f  max %.3f  std %.3f" %
          (proba.min(), proba.mean(), proba.max(), proba.std()))
    if auc < 0.60:
        print(">>> VERDICT: AUC near 0.5. The features do NOT predict this label. "
              "The DATASET (labels or features) is the problem, not the model.")
    else:
        print(">>> VERDICT: the features carry signal. If your deployed model still gives "
              "constant output, suspect the model/API/dashboard wiring (section 4).")

    section("4. SENSITIVITY TEST (one feature at a time, others at median)")
    base = Xf.median()
    final = clf.fit(Xf, y)
    model = final
    if MODEL_PATH:
        import joblib
        model = joblib.load(MODEL_PATH)
        names = getattr(model, "feature_names_in_", None)
        if names is None and hasattr(model, "get_booster"):
            names = model.get_booster().feature_names
        print("deployed model expects features:", list(names) if names is not None else "unknown")
        print("training CSV features          :", list(X.columns))
        if names is not None and list(names) != list(X.columns):
            print(">>> MISMATCH between deployed model features and this CSV. Check the dashboard payload order/names.")
    for col in X.columns:
        lo, hi = X[col].quantile(0.05), X[col].quantile(0.95)
        if lo == hi:
            print(f"{col:22s} constant -> skipped")
            continue
        grid = np.linspace(lo, hi, 9)
        probes = pd.DataFrame([base] * len(grid))
        probes[col] = grid
        try:
            p = model.predict_proba(probes[X.columns])[:, 1]
        except Exception as e:
            print(f"{col:22s} model call failed: {e}")
            continue
        flag = "  <-- model IGNORES this input" if p.max() - p.min() < 0.02 else ""
        print(f"{col:22s} prob {p.min():.3f} -> {p.max():.3f}  (range {p.max() - p.min():.3f}){flag}")


if __name__ == "__main__":
    main()
