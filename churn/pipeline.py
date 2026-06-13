"""Build scikit-learn preprocessing + model pipelines.

Wrapping preprocessing and the estimator in a single Pipeline means the exact
same transformations are applied at training and prediction time, with no risk
of leaking test-set statistics into the fit.
"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numeric_cols, categorical_cols) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )


def build_models(numeric_cols, categorical_cols) -> dict[str, Pipeline]:
    """Two contrasting models: a linear baseline and a tree ensemble.

    Both use class_weight='balanced' because churners are the minority class
    (~27%); without it the models optimise accuracy by under-predicting churn.
    """
    pre = build_preprocessor(numeric_cols, categorical_cols)
    return {
        "logistic_regression": Pipeline([
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("pre", pre),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=None, min_samples_leaf=2,
                class_weight="balanced", random_state=0, n_jobs=-1)),
        ]),
    }
