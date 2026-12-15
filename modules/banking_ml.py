"""
Machine Learning for Banking Profitability Classification

Targets:
1. ROA (%): 1 if ROA is above its overall sample mean, otherwise 0.
2. ROE (%): 1 if ROE is above its overall sample mean, otherwise 0.
3. NIM (%): 1 if NIM is above its overall sample mean, otherwise 0.

Predictors:
All eligible numeric financial indicators except the selected target
and the Group identifier. Bank is used for group-wise validation.
Fiscal Year Start is included as a numeric time control.

Models:
- Logistic Regression
- Decision Tree
- Random Forest

Class imbalance:
SMOTE is applied to training data only when the training
majority/minority ratio reaches 1.5:1.

Validation:
- Bank-wise holdout testing.
- Group-aware cross-validation.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


TARGETS = [
    "ROA (%)",
    "ROE (%)",
    "NIM (%)",
]


# ============================================================
# 1. DATA PREPARATION
# ============================================================

def _fiscal_year_start(values: pd.Series) -> pd.Series:
    """
    Convert FY2016-17 or FY 2016-17 into numeric year 2016.
    """

    text = (
        values.astype("string")
        .str.strip()
    )

    year = text.str.extract(
        r"(\d{4})",
        expand=False
    )

    return pd.to_numeric(
        year,
        errors="coerce"
    )


def prepare_profitability_data(
    data: pd.DataFrame,
    target: str,
) -> dict[str, Any]:
    """
    Prepare predictors and construct the binary target.

    Class 1: target value strictly greater than the overall mean.
    Class 0: target value equal to or below the overall mean.

    The selected dependent variable is never included as a predictor.
    """

    if target not in TARGETS:
        raise ValueError(
            f"Target must be one of {TARGETS}"
        )

    if target not in data.columns:
        raise ValueError(
            f"Required target column '{target}' is missing."
        )

    if "Bank" not in data.columns:
        raise ValueError(
            "The Bank column is required for bank-wise validation."
        )

    work = data.copy()

    work["Bank"] = (
        work["Bank"]
        .astype("string")
        .str.strip()
    )

    # Convert the target into numeric values.
    work[target] = pd.to_numeric(
        work[target],
        errors="coerce"
    )

    work[target] = work[target].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # The target-specific model uses all observations with
    # a valid value for that target.
    work = work.loc[
        work[target].notna()
        & work["Bank"].notna()
    ].copy()

    if len(work) < 40:
        raise ValueError(
            f"Only {len(work)} valid observations are available "
            f"for {target}. At least 40 are required."
        )

    # Calculate the full-sample average after the existing
    # banking_data loader has standardised percentage units.
    mean_cutoff = float(
        work[target].mean()
    )

    # Binary dependent variable.
    y = (
        work[target] > mean_cutoff
    ).astype(int)

    y.name = (
        target
        .replace(" (%)", "_Class")
        .replace(" ", "")
    )

    # Fiscal year control variable.
    if "Fiscal Year" in work.columns:

        work["Fiscal Year Start"] = (
            _fiscal_year_start(
                work["Fiscal Year"]
            )
        )

    # Convert all other eligible fields to numeric.
    # Non-numeric text fields such as Notes are not predictors.
    excluded_text = {
        "Bank",
        "Fiscal Year",
        "Source Checked?",
        "Notes",
    }

    for column in work.columns:

        if column not in excluded_text:

            work[column] = pd.to_numeric(
                work[column],
                errors="coerce"
            )

            work[column] = work[column].replace(
                [np.inf, -np.inf],
                np.nan
            )

    # Select every available numeric predictor except:
    # 1. The selected dependent variable.
    # 2. The Group identifier.
    # 3. Entirely missing fields.
    excluded_features = {
        target,
        "Group",
    }

    feature_columns = [
        column
        for column in work.select_dtypes(
            include=[np.number]
        ).columns
        if column not in excluded_features
        and not str(column).lower().startswith("unnamed")
        and work[column].notna().any()
    ]

    if len(feature_columns) < 2:
        raise ValueError(
            "Fewer than two usable independent variables were found."
        )

    X = work[feature_columns].copy()

    # Bank and year remain metadata, not numeric predictors.
    metadata_columns = [
        column
        for column in ["Bank", "Fiscal Year"]
        if column in work.columns
    ]

    metadata = work[
        metadata_columns
    ].copy()

    target_values = work[target].copy()

    return {
        "X": X,
        "y": y,
        "metadata": metadata,
        "target_values": target_values,
        "mean_cutoff": mean_cutoff,
        "features": feature_columns,
        "n_observations": len(work),
    }


# ============================================================
# 2. CLASSIFICATION METRICS
# ============================================================

def classification_metrics(
    y_true,
    probabilities,
    threshold: float = 0.50,
) -> dict[str, float | int]:
    """
    Calculate accuracy, sensitivity, specificity,
    false-positive rate, precision, F1 and ROC-AUC.
    """

    y_true = np.asarray(
        y_true,
        dtype=int
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1]
    ).ravel()

    # Sensitivity = TP / (TP + FN)
    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0.0
    )

    # Specificity = TN / (TN + FP)
    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0.0
    )

    # False positive rate = FP / (FP + TN)
    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0 else 0.0
    )

    if len(np.unique(y_true)) == 2:

        auc = float(
            roc_auc_score(
                y_true,
                probabilities
            )
        )

    else:

        auc = np.nan

    return {
        "Accuracy": float(
            accuracy_score(y_true, predicted)
        ),

        "Sensitivity": float(
            sensitivity
        ),

        "Specificity": float(
            specificity
        ),

        "False Positive Rate": float(
            false_positive_rate
        ),

        "Precision": float(
            precision_score(
                y_true,
                predicted,
                zero_division=0
            )
        ),

        "F1 Score": float(
            f1_score(
                y_true,
                predicted,
                zero_division=0
            )
        ),

        "ROC-AUC": auc,

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


# ============================================================
# 3. MACHINE LEARNING ALGORITHMS
# ============================================================

def _estimators(
    random_state: int = 42
) -> dict[str, Any]:

    return {

        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            solver="liblinear",
            random_state=random_state
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=3,
            min_samples_leaf=4,
            min_samples_split=8,
            random_state=random_state
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1
        ),

    }


# ============================================================
# 4. MODEL PIPELINE
# ============================================================

def _pipeline(
    estimator,
    use_smote: bool,
    k_neighbors: int,
    random_state: int,
):
    """
    Imputation and scaling are fitted only on training data.
    SMOTE, if activated, is applied inside this pipeline.
    """

    steps = [

        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),

        (
            "scaler",
            StandardScaler()
        ),

    ]

    if use_smote:

        steps.append(
            (
                "smote",
                SMOTE(
                    random_state=random_state,
                    k_neighbors=k_neighbors,
                    sampling_strategy="auto"
                )
            )
        )

    steps.append(
        (
            "classifier",
            clone(estimator)
        )
    )

    return ImbPipeline(steps)


# ============================================================
# 5. COMPLETE PROFITABILITY MODELLING FUNCTION
# ============================================================

def run_profitability_models(
    data: pd.DataFrame,
    target: str,
    random_state: int = 42,
    test_size: float = 0.25,
    imbalance_threshold: float = 1.50,
) -> dict[str, Any]:
    """
    Train and compare Logistic Regression, Decision Tree
    and Random Forest.

    Uses a bank-wise holdout so that the same bank does not
    appear in both training and test data.

    Cross-validation is also group-aware.

    SMOTE is applied only to training folds and the final
    training dataset when class imbalance meets the threshold.
    """

    prepared = prepare_profitability_data(
        data,
        target
    )

    X = prepared["X"]
    y = prepared["y"]
    metadata = prepared["metadata"]

    groups = metadata["Bank"].astype(str)

    if groups.nunique() < 4:
        raise ValueError(
            "At least four different banks are required for "
            "bank-wise holdout and cross-validation."
        )

    # --------------------------------------------------------
    # A. BANK-WISE TRAIN / TEST SPLIT
    # --------------------------------------------------------

    outer = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=random_state
    )

    candidates = []

    for fold_id, (train_idx, test_idx) in enumerate(
        outer.split(X, y, groups)
    ):

        y_train_candidate = y.iloc[train_idx]
        y_test_candidate = y.iloc[test_idx]

        if (
            y_train_candidate.nunique() < 2
            or y_test_candidate.nunique() < 2
        ):
            continue

        size_gap = abs(
            len(test_idx) / len(X) - test_size
        )

        class_gap = abs(
            y_test_candidate.mean() - y.mean()
        )

        candidates.append(
            (
                size_gap + class_gap,
                fold_id,
                train_idx,
                test_idx
            )
        )

    if not candidates:
        raise ValueError(
            "Could not create a bank-wise holdout with both "
            "classes in the training and test sets."
        )

    _, _, train_idx, test_idx = min(
        candidates,
        key=lambda item: item[0]
    )

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    meta_test = metadata.iloc[test_idx].copy()

    target_test_values = (
        prepared["target_values"]
        .iloc[test_idx]
        .copy()
    )

    train_groups = groups.iloc[train_idx]
    test_groups = groups.iloc[test_idx]

    if set(train_groups).intersection(set(test_groups)):
        raise RuntimeError(
            "Bank leakage detected between training and test sets."
        )

    # --------------------------------------------------------
    # B. CHECK CLASS IMBALANCE
    # --------------------------------------------------------

    train_counts = (
        y_train.value_counts()
        .reindex([0, 1], fill_value=0)
    )

    full_counts = (
        y.value_counts()
        .reindex([0, 1], fill_value=0)
    )

    minority = int(train_counts.min())
    majority = int(train_counts.max())

    imbalance_ratio = (
        majority / minority
        if minority > 0 else np.inf
    )

    apply_smote = (
        imbalance_ratio >= imbalance_threshold
        and minority >= 3
    )

    # --------------------------------------------------------
    # C. GROUP-AWARE CROSS-VALIDATION
    # --------------------------------------------------------

    cv_splits = None

    for n_splits in [3, 2]:

        if train_groups.nunique() < n_splits:
            continue

        cv_candidate = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )

        split_list = list(
            cv_candidate.split(
                X_train,
                y_train,
                train_groups
            )
        )

        valid = all(
            y_train.iloc[fit_idx].nunique() == 2
            and y_train.iloc[val_idx].nunique() == 2
            for fit_idx, val_idx in split_list
        )

        if valid:
            cv_splits = split_list
            break

    if cv_splits is None:
        raise ValueError(
            "Could not create group-aware cross-validation folds "
            "with both classes in every fold."
        )

    # Choose the largest safe SMOTE neighbour count across folds.
    if apply_smote:

        min_fold_minority = min(
            int(
                y_train.iloc[fit_idx]
                .value_counts()
                .min()
            )
            for fit_idx, _ in cv_splits
        )

        if min_fold_minority < 2:
            raise ValueError(
                "SMOTE cannot be applied safely because a CV "
                "training fold has fewer than two minority cases."
            )

        smote_k = max(
            1,
            min(3, min_fold_minority - 1)
        )

    else:

        smote_k = 1

    # --------------------------------------------------------
    # D. MODEL TRAINING AND EVALUATION
    # --------------------------------------------------------

    results = []
    cv_rows = []

    test_probabilities = {}
    decision_tree_pipelines = {}
    feature_importances = {}

    variants = [
        ("Original", False)
    ]

    if apply_smote:
        variants.append(
            ("SMOTE", True)
        )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    for variant_name, use_smote in variants:

        for model_name, estimator in _estimators(
            random_state
        ).items():

            model = _pipeline(
                estimator=estimator,
                use_smote=use_smote,
                k_neighbors=smote_k,
                random_state=random_state
            )

            # Cross-validation is performed only on the training sample.
            # Each pipeline fits its imputer, scaler and SMOTE inside
            # the relevant training fold.
            with warnings.catch_warnings():

                warnings.simplefilter("ignore")

                cv_output = cross_validate(
                    model,
                    X_train,
                    y_train,
                    cv=cv_splits,
                    scoring=scoring,
                    return_train_score=False,
                    n_jobs=1,
                    error_score="raise"
                )

            # Fit the final model on the complete training sample.
            model.fit(
                X_train,
                y_train
            )

            test_probability = (
                model.predict_proba(X_test)[:, 1]
            )

            train_probability = (
                model.predict_proba(X_train)[:, 1]
            )

            metrics = classification_metrics(
                y_test,
                test_probability,
                threshold=0.50
            )

            train_auc = roc_auc_score(
                y_train,
                train_probability
            )

            cv_auc_mean = float(
                np.mean(cv_output["test_roc_auc"])
            )

            cv_auc_sd = float(
                np.std(
                    cv_output["test_roc_auc"],
                    ddof=1
                )
            )

            test_gap = float(
                train_auc - metrics["ROC-AUC"]
            )

            cv_gap = float(
                train_auc - cv_auc_mean
            )

            overfit = (
                test_gap > 0.15
                or cv_gap > 0.15
            )

            model_key = (
                f"{variant_name} | {model_name}"
            )

            test_probabilities[model_key] = (
                test_probability
            )

            results.append({

                "Model": model_name,

                "Training data": variant_name,

                **metrics,

                "Train ROC-AUC": float(train_auc),

                "CV ROC-AUC (Mean)": cv_auc_mean,

                "CV ROC-AUC (SD)": cv_auc_sd,

                "Train-Test AUC Gap": test_gap,

                "Train-CV AUC Gap": cv_gap,

                "Overfitting flag": (
                    "Review"
                    if overfit
                    else "No large gap"
                ),

            })

            cv_rows.append({

                "Model": model_name,

                "Training data": variant_name,

                "CV folds": len(cv_splits),

                "CV Accuracy (Mean)": float(
                    np.mean(cv_output["test_accuracy"])
                ),

                "CV Precision (Mean)": float(
                    np.mean(cv_output["test_precision"])
                ),

                "CV Sensitivity (Mean)": float(
                    np.mean(cv_output["test_recall"])
                ),

                "CV F1 (Mean)": float(
                    np.mean(cv_output["test_f1"])
                ),

                "CV ROC-AUC (Mean)": cv_auc_mean,

                "CV ROC-AUC (SD)": cv_auc_sd,

            })

            # Save the Decision Tree pipeline for visualisation.
            if model_name == "Decision Tree":

                decision_tree_pipelines[variant_name] = (
                    model
                )

            # Save Random Forest feature importance.
            if model_name == "Random Forest":

                importance = pd.DataFrame({

                    "Feature": prepared["features"],

                    "Importance": (
                        model.named_steps["classifier"]
                        .feature_importances_
                    ),

                })

                feature_importances[variant_name] = (
                    importance
                    .sort_values(
                        "Importance",
                        ascending=False
                    )
                    .reset_index(drop=True)
                )

    # --------------------------------------------------------
    # E. CLASS COUNTS BEFORE AND AFTER SMOTE
    # --------------------------------------------------------

    after_counts = train_counts.copy()

    if apply_smote:

        imputer = SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )

        scaler = StandardScaler()

        X_ready = scaler.fit_transform(
            imputer.fit_transform(X_train)
        )

        _, y_balanced = SMOTE(
            random_state=random_state,
            k_neighbors=smote_k,
            sampling_strategy="auto"
        ).fit_resample(
            X_ready,
            y_train
        )

        after_counts = (
            pd.Series(y_balanced)
            .value_counts()
            .reindex([0, 1], fill_value=0)
        )

    class_balance = pd.DataFrame({

        "Class": [0, 1],

        "Meaning": [
            "At or below target mean",
            "Above target mean"
        ],

        "Full dataset": [
            int(full_counts[0]),
            int(full_counts[1])
        ],

        "Training before SMOTE": [
            int(train_counts[0]),
            int(train_counts[1])
        ],

        "Training after SMOTE": [
            int(after_counts[0]),
            int(after_counts[1])
        ],

    })

    # --------------------------------------------------------
    # F. COMPARISON AND PREDICTION TABLES
    # --------------------------------------------------------

    results_table = (
        pd.DataFrame(results)
        .sort_values(
            ["ROC-AUC", "F1 Score"],
            ascending=False
        )
        .reset_index(drop=True)
    )

    cv_table = pd.DataFrame(cv_rows)

    prediction_table = meta_test.copy()

    prediction_table.insert(
        0,
        "Original row index",
        meta_test.index.astype(str)
    )

    prediction_table[
        f"Actual {target}"
    ] = target_test_values

    prediction_table["Actual class"] = y_test

    for model_key, probabilities in test_probabilities.items():

        column_name = (
            "Probability: "
            + model_key.replace(" | ", " — ")
        )

        prediction_table[column_name] = (
            probabilities
        )

    return {

        "target": target,

        "mean_cutoff": prepared["mean_cutoff"],

        "n_observations": prepared["n_observations"],

        "features": prepared["features"],

        "class_balance": class_balance,

        "imbalance_ratio": float(imbalance_ratio),

        "imbalance_threshold": float(imbalance_threshold),

        "smote_applied": bool(apply_smote),

        "smote_k_neighbors": int(smote_k),

        "train_rows": len(X_train),

        "test_rows": len(X_test),

        "train_banks": sorted(
            train_groups.unique().tolist()
        ),

        "test_banks": sorted(
            test_groups.unique().tolist()
        ),

        "results_table": results_table,

        "cv_table": cv_table,

        "test_probabilities": test_probabilities,

        "y_test": y_test,

        "prediction_table": prediction_table,

        "decision_tree_pipelines": decision_tree_pipelines,

        "feature_importances": feature_importances,

    }