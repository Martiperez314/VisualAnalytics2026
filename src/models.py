"""The four regression models, their tuning and their evaluation."""
import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor

from .config import MODELS_DIR

SEED = 42

# name -> (estimator, search space, uses one-hot input)
MODELS = {
    "Ridge": (
        Ridge(),
        {"alpha": loguniform(1e-3, 1e3)},
        True,
    ),
    "Decision Tree": (
        DecisionTreeRegressor(random_state=SEED),
        {"max_depth": randint(3, 20), "min_samples_leaf": randint(1, 50)},
        False,
    ),
    "Random Forest": (
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        {"n_estimators": randint(50, 200), "max_depth": randint(5, 20),
         "min_samples_leaf": randint(1, 30), "max_features": uniform(0.3, 0.7)},
        False,
    ),
    "LightGBM": (
        LGBMRegressor(random_state=SEED, verbose=-1),
        {"n_estimators": randint(100, 600), "learning_rate": loguniform(0.01, 0.2),
         "num_leaves": randint(8, 64), "min_child_samples": randint(5, 60)},
        False,
    ),
}


def tune(name, X, y, n_iter=20, cv=5):
    """RandomizedSearchCV: 20 random combinations, 5 folds, lowest MAE wins.

    The rows are sorted by year and the folds are not shuffled, so every fold
    is a block of consecutive years.
    """
    estimator, space, _ = MODELS[name]
    search = RandomizedSearchCV(
        estimator, space, n_iter=n_iter, cv=KFold(n_splits=cv, shuffle=False),
        scoring="neg_mean_absolute_error", random_state=SEED, n_jobs=1 if name == "Random Forest" else -1)
    search.fit(X, y)
    return search


def tune_or_load(name, X, y, retrain=False):
    """Run the search once and keep the best parameters in models/search/, so the
    notebook can be re-run in seconds. Set retrain=True to search again.

    Returns the best parameters, their cross-validated MAE and the model refitted
    on all the training years with those parameters.
    """
    path = MODELS_DIR / "search" / f"{name.lower().replace(' ', '_')}.json"
    if path.exists() and not retrain:
        with open(path) as f:
            found = json.load(f)
    else:
        search = tune(name, X, y)
        found = {"best_params": search.best_params_, "cv_mae": -search.best_score_}
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(found, f, indent=2, default=float)
    params = {k: (int(v) if isinstance(v, float) and v.is_integer() and k not in ("alpha", "max_features", "learning_rate") else v)
              for k, v in found["best_params"].items()}
    model = clone(MODELS[name][0]).set_params(**params).fit(X, y)
    return params, found["cv_mae"], model


def metrics(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def save(models: dict, results: pd.DataFrame, params: dict):
    MODELS_DIR.mkdir(exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib", compress=3)
    results.to_csv(MODELS_DIR / "test_metrics.csv")
    with open(MODELS_DIR / "best_params.json", "w") as f:
        json.dump(params, f, indent=2, default=float)


def load(name):
    return joblib.load(MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib")
