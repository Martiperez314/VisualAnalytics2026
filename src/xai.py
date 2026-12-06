"""SHAP explanations for the four models, always shown per original feature.

Ridge works on one-hot columns (District_1 ... District_10). Thanks to the
additivity of Shapley values, the SHAP values of those columns can be summed
to get one value per original feature, so all models are explained with the
same seven factors.
"""
import numpy as np
import pandas as pd
import shap

from .config import FEATURES, FEATURE_LABELS
from .features import encode_for_linear, encode_for_trees, linear_columns_to_features
from .models import MODELS


def explain(name, model, rows: pd.DataFrame, background: pd.DataFrame) -> shap.Explanation:
    """Return a SHAP Explanation with one column per original feature."""
    one_hot = MODELS[name][2]
    if one_hot:
        X, B = encode_for_linear(rows), encode_for_linear(background)
        explainer = shap.LinearExplainer(model, B)
        raw = explainer(X)
        groups = linear_columns_to_features(X.columns)
        values = pd.DataFrame(raw.values, columns=X.columns).T.groupby(groups).sum().T[FEATURES].values
        base = np.full(len(rows), float(np.ravel(raw.base_values)[0]))
    else:
        X = encode_for_trees(rows)
        explainer = shap.TreeExplainer(model)
        raw = explainer(X)
        values, base = raw.values, np.ravel(raw.base_values)

    return shap.Explanation(
        values=values, base_values=base,
        data=encode_for_trees(rows).values,
        feature_names=[FEATURE_LABELS[f] for f in FEATURES])


def predict(name, model, rows: pd.DataFrame) -> np.ndarray:
    X = encode_for_linear(rows) if MODELS[name][2] else encode_for_trees(rows)
    return np.clip(model.predict(X), 0, None)
