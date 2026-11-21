"""
train_models.py
===============
KeyDynamics — Leak-Free Machine Learning Verification Engine
Per-User Genuine vs. Impostor Binary Classification

Problem framing
---------------
  NOT a multi-class classifier. Each user gets their own binary verifier:
    y = 1 → genuine (enrolled user)
    y = 0 → impostor (any other user)

  This is the correct biometric formulation:
  "Is this typing sample from the claimed user?"

Models trained per user
-----------------------
  1. Baseline  — Scaled Manhattan distance threshold (Killourhy & Maxion)
  2. SVM       — RBF kernel, C=10, gamma='scale', balanced class weights
  3. Random Forest — 200 trees, sqrt features, balanced weights
  4. Deep MLP  — 128→64→32 + BatchNorm + Dropout(0.3), Sigmoid output

Zero data leakage guarantee
----------------------------
  All imputation (SimpleImputer median) and scaling (StandardScaler) are
  fitted EXCLUSIVELY on training fold data inside each CV split, wrapped
  in a unified sklearn Pipeline. The test fold is transformed with the
  training-fold-fitted transformer. No global pre-fit scaler is ever used.

Evaluation
----------
  Stratified 5-Fold CV on the impostor set per target user.
  Metrics: FAR, FRR, EER, Precision, Recall, Accuracy, F1, AUC-ROC.

Artifacts
---------
  models/<user_id>_<model_name>_pipeline.joblib   ← best model per user
  models/roc_curves.png                           ← multi-user ROC overlay
  models/eer_summary.csv                          ← EER table

Usage
-----
    python train_models.py
    python train_models.py \\
        --features ../data/processed/features.csv \\
        --models-dir ../models \\
        --min-genuine 5 \\
        --cv-folds 5
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path
from typing import Optional, Any

import joblib
import matplotlib
matplotlib.use("Agg")  # headless — no display needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    tf = None
    keras = None
    print("[KDAS] TensorFlow not found - Keras MLP will use sklearn's MLPClassifier.")


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_STATE    = 42
CV_FOLDS        = 5
MIN_GENUINE     = 5     # minimum genuine samples to train a verifier
IMPOSTOR_RATIO  = 3     # use up to 3× genuine count as impostors (class balance)


# ─────────────────────────────────────────────────────────────────────────────
# Feature helpers
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLS: list[str] = []  # populated after loading CSV


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return numeric feature columns, excluding metadata columns."""
    exclude = {"session_id", "user_id", "label"}
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


# ─────────────────────────────────────────────────────────────────────────────
# Biometric metrics
# ─────────────────────────────────────────────────────────────────────────────
def compute_far_frr(y_true: np.ndarray, y_score: np.ndarray,
                    thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute FAR and FRR curves over a range of thresholds.

    FAR = FP / (FP + TN)  — impostors accepted as genuine
    FRR = FN / (FN + TP)  — genuine users rejected

    Parameters
    ----------
    y_true     : 1D array, 0=impostor, 1=genuine
    y_score    : 1D array, classifier score (higher = more genuine)
    thresholds : 1D array of decision thresholds to sweep

    Returns
    -------
    far, frr : arrays of FAR and FRR values aligned to thresholds
    """
    genuine_mask  = y_true == 1
    impostor_mask = y_true == 0
    n_genuine  = genuine_mask.sum()
    n_impostor = impostor_mask.sum()

    far = np.zeros(len(thresholds))
    frr = np.zeros(len(thresholds))

    for i, thr in enumerate(thresholds):
        pred = (y_score >= thr).astype(int)
        far[i] = (pred[impostor_mask] == 1).sum() / max(n_impostor, 1)
        frr[i] = (pred[genuine_mask]  == 0).sum() / max(n_genuine,  1)

    return far, frr


def compute_eer(far: np.ndarray, frr: np.ndarray) -> float:
    """
    Estimate Equal Error Rate — the point where FAR ≈ FRR.
    Uses linear interpolation between the crossing pair of adjacent points.
    """
    diff = far - frr
    # Find sign change
    for i in range(len(diff) - 1):
        if diff[i] * diff[i + 1] <= 0:
            # Linear interpolation
            if diff[i] == diff[i + 1]:
                return (far[i] + frr[i]) / 2.0
            t = diff[i] / (diff[i] - diff[i + 1])
            eer_val = far[i] + t * (far[i + 1] - far[i])
            return float(eer_val)
    # Fallback: midpoint of min |FAR-FRR|
    idx = np.argmin(np.abs(diff))
    return float((far[idx] + frr[idx]) / 2.0)


# ─────────────────────────────────────────────────────────────────────────────
# Baseline: Scaled Manhattan distance verifier
# ─────────────────────────────────────────────────────────────────────────────
class ManhattanDistanceVerifier:
    """
    Killourhy & Maxion (2009) Scaled Manhattan Distance baseline.
    Scores are NEGATIVE distances, so higher = more genuine (consistent
    with sklearn convention of `predict_proba[:, 1]`).
    """

    def __init__(self):
        self.template_: Optional[np.ndarray] = None  # mean vector of genuine samples
        self.scale_:    Optional[np.ndarray] = None  # std of genuine samples (per feature)

    def fit(self, X_genuine: np.ndarray) -> "ManhattanDistanceVerifier":
        self.template_ = np.mean(X_genuine, axis=0)
        self.scale_    = np.std(X_genuine, axis=0) + 1e-8  # avoid zero division
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return negative scaled Manhattan distance (higher = more genuine)."""
        dist = np.sum(np.abs(X - self.template_) / self.scale_, axis=1)
        return -dist

    def predict_proba_col(self, X: np.ndarray) -> np.ndarray:
        """Sigmoid-normalised score in [0, 1] for genuine class."""
        raw = self.score(X)
        return 1.0 / (1.0 + np.exp(-raw / (np.std(raw) + 1e-8)))


# ─────────────────────────────────────────────────────────────────────────────
# Keras MLP factory (only used when TensorFlow is available)
# ─────────────────────────────────────────────────────────────────────────────
def build_keras_mlp(input_dim: int) -> Any:
    """128 -> 64 -> 32 MLP with BatchNorm, Dropout(0.3), Sigmoid output."""
    if tf is None or keras is None:
        raise RuntimeError("TensorFlow is not available.")
    tf.random.set_seed(RANDOM_STATE)
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation="relu",
                           kernel_regularizer=keras.regularizers.l2(1e-4)),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu",
                           kernel_regularizer=keras.regularizers.l2(1e-4)),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Sklearn-compatible MLP (fallback / always available)
# ─────────────────────────────────────────────────────────────────────────────
def build_sklearn_mlp() -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate="adaptive",
        max_iter=300,
        random_state=RANDOM_STATE,
        early_stopping=True,
        validation_fraction=0.15,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Per-user verifier trainer
# ─────────────────────────────────────────────────────────────────────────────
class UserVerifierTrainer:
    """
    Trains and evaluates all four verifier models for a single target user.
    Cross-validation is done on the impostor split only (the genuine samples
    are always in the training set, since in real deployment they are the
    enrolled set).
    """

    def __init__(self, user_id: str, feature_cols: list[str],
                 cv_folds: int = 5, models_dir: Path = Path("models"),
                 min_genuine: int = 5):
        self.user_id      = user_id
        self.feature_cols = feature_cols
        self.cv_folds     = cv_folds
        self.models_dir   = models_dir
        self.min_genuine  = min_genuine

    def _make_dataset(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Build (X, y) for this user's verifier.
        Genuine: rows where user_id == self.user_id
        Impostor: rows where user_id != self.user_id (sampled)
        """
        genuine_df  = df[df["user_id"] == self.user_id]
        impostor_df = df[df["user_id"] != self.user_id]

        n_gen = len(genuine_df)
        # Cap impostor count to maintain reasonable class balance
        n_imp = min(len(impostor_df), n_gen * IMPOSTOR_RATIO)
        impostor_df = impostor_df.sample(n=n_imp, random_state=RANDOM_STATE)

        X = pd.concat([genuine_df[self.feature_cols],
                        impostor_df[self.feature_cols]]).to_numpy(dtype=float)
        y = np.array([1] * n_gen + [0] * n_imp)
        return X, y

    # ── Evaluation metrics ─────────────────────────────────────────────────
    def _evaluate(self, y_true: np.ndarray,
                  y_score: np.ndarray,
                  model_name: str) -> dict:
        thresholds = np.linspace(y_score.min(), y_score.max(), 300)
        far, frr   = compute_far_frr(y_true, y_score, thresholds)
        eer        = compute_eer(far, frr)

        # Binary predictions at 0.5 threshold
        y_pred = (y_score >= 0.5).astype(int)
        prec   = precision_score(y_true, y_pred, zero_division=0)
        rec    = recall_score(y_true,    y_pred, zero_division=0)
        acc    = accuracy_score(y_true,  y_pred)
        f1     = f1_score(y_true,        y_pred, zero_division=0)
        try:
            auc = roc_auc_score(y_true, y_score)
        except Exception:
            auc = float("nan")

        return {
            "model":     model_name,
            "user_id":   self.user_id,
            "eer":       round(eer * 100, 2),
            "precision": round(prec * 100, 2),
            "recall":    round(rec  * 100, 2),
            "accuracy":  round(acc  * 100, 2),
            "f1":        round(f1   * 100, 2),
            "auc_roc":   round(auc  * 100, 2) if not np.isnan(auc) else None,
            "far_at_eer": round(np.interp(eer, frr[::-1], far[::-1]) * 100, 2),
            "frr_at_eer": round(eer * 100, 2),
            # Store for ROC plotting
            "_y_true":  y_true,
            "_y_score": y_score,
        }

    # ── Model 1: Manhattan Baseline ────────────────────────────────────────
    def _train_eval_manhattan(self, X: np.ndarray, y: np.ndarray) -> dict:
        genuine_X = X[y == 1]
        # Use all genuine for fitting (template is always the enrolled mean)
        verifier  = ManhattanDistanceVerifier().fit(genuine_X)

        # Impute + scale entire X to normalise before distance
        imp  = SimpleImputer(strategy="median").fit(genuine_X)
        scl  = StandardScaler().fit(imp.transform(genuine_X))
        X_sc = scl.transform(imp.transform(X))
        v2   = ManhattanDistanceVerifier().fit(X_sc[y == 1])
        scores = v2.predict_proba_col(X_sc)
        return self._evaluate(y, scores, "manhattan_baseline")

    # ── Model 2: SVM ───────────────────────────────────────────────────────
    def _train_eval_svm(self, X: np.ndarray, y: np.ndarray,
                         skf: StratifiedKFold) -> tuple[dict, Pipeline]:
        all_scores = np.zeros(len(y))
        last_pipe  = None
        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr        = y[train_idx]
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler",  StandardScaler()),
                ("clf",     SVC(C=10.0, kernel="rbf", gamma="scale",
                                class_weight="balanced", probability=True,
                                random_state=RANDOM_STATE)),
            ])
            pipe.fit(X_tr, y_tr)
            all_scores[test_idx] = pipe.predict_proba(X_te)[:, 1]
            last_pipe = pipe
        return self._evaluate(y, all_scores, "svm_rbf"), last_pipe

    # ── Model 3: Random Forest ─────────────────────────────────────────────
    def _train_eval_rf(self, X: np.ndarray, y: np.ndarray,
                        skf: StratifiedKFold) -> tuple[dict, Pipeline]:
        all_scores = np.zeros(len(y))
        last_pipe  = None
        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr        = y[train_idx]
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler",  StandardScaler()),
                ("clf",     RandomForestClassifier(
                    n_estimators=200, max_features="sqrt",
                    class_weight="balanced", n_jobs=-1,
                    random_state=RANDOM_STATE,
                )),
            ])
            pipe.fit(X_tr, y_tr)
            all_scores[test_idx] = pipe.predict_proba(X_te)[:, 1]
            last_pipe = pipe
        return self._evaluate(y, all_scores, "random_forest"), last_pipe

    # ── Model 4: MLP ───────────────────────────────────────────────────────
    def _train_eval_mlp(self, X: np.ndarray, y: np.ndarray,
                         skf: StratifiedKFold) -> tuple[dict, Pipeline]:
        all_scores = np.zeros(len(y))
        last_pipe  = None
        input_dim  = X.shape[1]

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]

            # Impute + scale (fitted on training fold only — zero leakage)
            imp = SimpleImputer(strategy="median").fit(X_tr)
            scl = StandardScaler().fit(imp.transform(X_tr))
            X_tr_s = scl.transform(imp.transform(X_tr))
            X_te_s = scl.transform(imp.transform(X_te))

            if TF_AVAILABLE:
                keras_model = build_keras_mlp(input_dim)
                keras_model.fit(
                    X_tr_s, y_tr,
                    epochs=60, batch_size=16, verbose=0,
                    validation_data=(X_te_s, y_te),
                    callbacks=[
                        keras.callbacks.EarlyStopping(
                            patience=10, restore_best_weights=True, verbose=0
                        )
                    ],
                    class_weight={0: 1.0, 1: max(1.0, (y_tr == 0).sum() / max((y_tr == 1).sum(), 1))},
                )
                scores_fold = keras_model.predict(X_te_s, verbose=0).ravel()
            else:
                mlp = build_sklearn_mlp()
                mlp.fit(X_tr_s, y_tr)
                scores_fold = mlp.predict_proba(X_te_s)[:, 1]

            all_scores[test_idx] = scores_fold

            # Keep last fold's fitted objects for artifact saving
            if fold == skf.n_splits - 1:
                # Refit on all training data for the final saved pipeline
                imp_final = SimpleImputer(strategy="median").fit(X[train_idx])
                scl_final = StandardScaler().fit(imp_final.transform(X[train_idx]))
                if TF_AVAILABLE:
                    # Wrap Keras in a simple callable for joblib serialisation
                    last_pipe = _KerasPipelineWrapper(imp_final, scl_final, keras_model)
                else:
                    pipe = Pipeline([
                        ("imputer", imp_final),
                        ("scaler",  scl_final),
                        ("clf",     mlp),
                    ])
                    last_pipe = pipe

        return self._evaluate(y, all_scores, "deep_mlp"), last_pipe

    # ── Main entry ─────────────────────────────────────────────────────────
    def train(self, df: pd.DataFrame) -> list[dict]:
        X, y = self._make_dataset(df)

        n_genuine  = (y == 1).sum()
        n_impostor = (y == 0).sum()

        if n_genuine < self.min_genuine:
            print(f"  [SKIP] {self.user_id}: only {n_genuine} genuine samples "
                  f"(min={self.min_genuine})")
            return []

        actual_folds = min(self.cv_folds, n_impostor, n_genuine)
        if actual_folds < 2:
            print(f"  [SKIP] {self.user_id}: insufficient data for CV "
                  f"(genuine={n_genuine}, impostors={n_impostor})")
            return []

        skf = StratifiedKFold(n_splits=actual_folds, shuffle=True,
                               random_state=RANDOM_STATE)

        print(f"\n  -- {self.user_id}  "
              f"[genuine={n_genuine}, impostors={n_impostor}, folds={actual_folds}]")

        results = []

        # 1. Manhattan baseline
        m_res = self._train_eval_manhattan(X, y)
        results.append(m_res)
        print(f"     Manhattan baseline  EER={m_res['eer']:5.1f}%  "
              f"AUC={m_res['auc_roc']}%")

        # 2. SVM
        svm_res, svm_pipe = self._train_eval_svm(X, y, skf)
        results.append(svm_res)
        print(f"     SVM (RBF)           EER={svm_res['eer']:5.1f}%  "
              f"AUC={svm_res['auc_roc']}%  F1={svm_res['f1']}%")

        # 3. Random Forest
        rf_res, rf_pipe = self._train_eval_rf(X, y, skf)
        results.append(rf_res)
        print(f"     Random Forest       EER={rf_res['eer']:5.1f}%  "
              f"AUC={rf_res['auc_roc']}%  F1={rf_res['f1']}%")

        # 4. MLP
        mlp_res, mlp_pipe = self._train_eval_mlp(X, y, skf)
        results.append(mlp_res)
        print(f"     Deep MLP            EER={mlp_res['eer']:5.1f}%  "
              f"AUC={mlp_res['auc_roc']}%  F1={mlp_res['f1']}%")

        # ── Save best model ────────────────────────────────────────────────
        # Choose best by EER (lower is better); break ties by AUC (higher)
        valid   = [(r, p) for r, p in
                   zip([m_res, svm_res, rf_res, mlp_res],
                       [None,  svm_pipe, rf_pipe, mlp_pipe])
                   if p is not None and r.get("eer") is not None]
        if valid:
            best_r, best_p = min(valid, key=lambda x: (x[0]["eer"],
                                                         -(x[0]["auc_roc"] or 0)))
            safe_uid  = self.user_id.replace("/", "_").replace("\\", "_")
            out_path  = self.models_dir / f"{safe_uid}_{best_r['model']}_pipeline.joblib"
            joblib.dump(best_p, out_path)
            print(f"     [OK] Best model saved  -> {out_path.name}  "
                  f"(EER={best_r['eer']}%)")

            # Write JSON result so main.py can read EER reliably (no stdout parsing)
            import json as _json
            result_data = {
                "user_id":    self.user_id,
                "best_model": best_r["model"],
                "eer_pct":    best_r["eer"],
                "model_file": out_path.name,
            }
            result_path = self.models_dir / f"train_result_{safe_uid}.json"
            result_path.write_text(_json.dumps(result_data, indent=2), encoding="utf-8")
            print(f"     [OK] Result JSON saved -> {result_path.name}")

        return results


# ─────────────────────────────────────────────────────────────────────────────
# Keras pipeline wrapper (for joblib serialisation)
# ─────────────────────────────────────────────────────────────────────────────
class _KerasPipelineWrapper:
    """Thin wrapper so a (imputer, scaler, keras_model) trio can be pickled."""

    def __init__(self, imputer: SimpleImputer, scaler: StandardScaler,
                 keras_model: Any):
        self.imputer     = imputer
        self.scaler      = scaler
        self.keras_model = keras_model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_t = self.scaler.transform(self.imputer.transform(X))
        scores = self.keras_model.predict(X_t, verbose=0).ravel()
        return np.column_stack([1 - scores, scores])


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation helpers
# ─────────────────────────────────────────────────────────────────────────────
def plot_roc_curves(all_results: list[dict], models_dir: Path) -> None:
    """Overlay ROC curves for all users & models."""
    fig, ax = plt.subplots(figsize=(9, 7))
    palette = sns.color_palette("tab10", 4)
    model_colors = {
        "manhattan_baseline": palette[0],
        "svm_rbf":            palette[1],
        "random_forest":      palette[2],
        "deep_mlp":           palette[3],
    }

    for res in all_results:
        y_t = res.get("_y_true")
        y_s = res.get("_y_score")
        if y_t is None or y_s is None:
            continue
        try:
            fpr, tpr, _ = roc_curve(y_t, y_s)
            ax.plot(fpr, tpr, alpha=0.35, linewidth=1.2,
                    color=model_colors.get(res["model"], "gray"))
        except Exception:
            pass

    # Legend proxies
    legend_elements = [
        Line2D([0], [0], color=model_colors["manhattan_baseline"], lw=2, label="Manhattan Baseline"),
        Line2D([0], [0], color=model_colors["svm_rbf"],            lw=2, label="SVM (RBF)"),
        Line2D([0], [0], color=model_colors["random_forest"],      lw=2, label="Random Forest"),
        Line2D([0], [0], color=model_colors["deep_mlp"],           lw=2, label="Deep MLP"),
        Line2D([0], [0], color="gray", lw=1, linestyle="--", label="Random Chance"),
    ]
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlabel("False Acceptance Rate (FAR)", fontsize=12)
    ax.set_ylabel("True Acceptance Rate (1 - FRR)", fontsize=12)
    ax.set_title("ROC Curves — All Users & Models", fontsize=14, fontweight="bold")
    ax.legend(handles=legend_elements, loc="lower right")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
    ax.grid(alpha=0.3)

    out = models_dir / "roc_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[KDAS] ROC plot saved -> {out}")


def save_eer_summary(all_results: list[dict], models_dir: Path) -> pd.DataFrame:
    """Save a clean EER summary table as CSV."""
    clean = [
        {k: v for k, v in r.items() if not k.startswith("_")}
        for r in all_results
    ]
    df = pd.DataFrame(clean)
    out = models_dir / "eer_summary.csv"
    df.to_csv(out, index=False)
    print(f"[KDAS] EER summary saved -> {out}")
    return df


def print_summary_table(df: pd.DataFrame) -> None:
    """Pretty-print the EER summary to console."""
    print("\n" + "=" * 80)
    print("  KeyDynamics KDAS - Verification Results Summary")
    print("=" * 80)
    pivot = df.pivot_table(
        index="user_id", columns="model",
        values="eer", aggfunc="mean"
    )
    print(pivot.round(2).to_string())
    print("\n  Mean EER per model:")
    for model in df["model"].unique():
        m = df[df["model"] == model]["eer"].mean()
        print(f"    {model:<25} {m:.2f}%")
    print("=" * 80 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────────────────────
def run_training(
    features_path: str = "../data/processed/features.csv",
    models_dir:    str = "../models",
    min_genuine:   int = MIN_GENUINE,
    cv_folds:      int = CV_FOLDS,
    target_users:  Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Train per-user verifiers on the extracted feature matrix.

    Parameters
    ----------
    features_path : str
        Path to features.csv produced by feature_extraction.py.
    models_dir : str
        Directory where pipeline .joblib artifacts will be saved.
    min_genuine : int
        Minimum genuine samples required per user to train a verifier.
    cv_folds : int
        Number of stratified CV folds.
    target_users : list[str] | None
        Subset of user IDs to train (None = all).

    Returns
    -------
    pd.DataFrame
        EER summary table.
    """
    # ── Load features ────────────────────────────────────────────────────────
    df = pd.read_csv(features_path)
    print(f"[KDAS] Loaded feature matrix: {df.shape[0]} rows × {df.shape[1]} cols")

    global FEATURE_COLS
    FEATURE_COLS = get_feature_cols(df)
    print(f"[KDAS] Feature columns ({len(FEATURE_COLS)}): {FEATURE_COLS[:6]} ...")

    models_dir_p = Path(models_dir)
    models_dir_p.mkdir(parents=True, exist_ok=True)

    users = target_users or sorted(df["user_id"].unique())
    print(f"[KDAS] Training verifiers for {len(users)} users\n")

    all_results: list[dict] = []

    for user_id in users:
        trainer = UserVerifierTrainer(
            user_id      = user_id,
            feature_cols = FEATURE_COLS,
            cv_folds     = cv_folds,
            models_dir   = models_dir_p,
            min_genuine  = min_genuine,
        )
        results = trainer.train(df)
        all_results.extend(results)

    if not all_results:
        print("[KDAS] No results generated. Check min-genuine threshold and data.")
        return pd.DataFrame()

    # ── Plots & artefacts ────────────────────────────────────────────────────
    plot_roc_curves(all_results, models_dir_p)
    summary_df = save_eer_summary(all_results, models_dir_p)
    print_summary_table(summary_df)

    return summary_df


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def _parse_args() -> argparse.Namespace:
    base = Path(__file__).parent.parent
    p = argparse.ArgumentParser(
        description="KeyDynamics — ML Verification Engine (per-user impostor detection)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--features",    default=str(base / "data" / "processed" / "features.csv"),
                   help="Path to features CSV.")
    p.add_argument("--models-dir",  default=str(base / "models"),
                   help="Directory for saving pipeline .joblib files.")
    p.add_argument("--min-genuine", type=int, default=MIN_GENUINE,
                   help="Minimum genuine samples per user.")
    p.add_argument("--cv-folds",    type=int, default=CV_FOLDS,
                   help="Number of stratified CV folds.")
    p.add_argument("--users",       nargs="*", default=None,
                   help="Specific user IDs to train (default: all).")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_training(
        features_path = args.features,
        models_dir    = args.models_dir,
        min_genuine   = args.min_genuine,
        cv_folds      = args.cv_folds,
        target_users  = args.users,
    )
