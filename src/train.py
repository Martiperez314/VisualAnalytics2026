"""Run the hyperparameter search from the command line, one model or all.

    python -m src.train                 # all four models
    python -m src.train "Random Forest" # just one

Results go to models/search/ and are reused by notebooks/02_models.ipynb.
"""
import sys
import time

import pandas as pd

from .config import TABLE_PATH, TRAIN_YEARS, TARGET
from .features import encode_for_linear, encode_for_trees
from .models import MODELS, tune_or_load

if __name__ == "__main__":
    names = sys.argv[1:] or list(MODELS)
    table = pd.read_csv(TABLE_PATH)
    train = table[table.year.isin(TRAIN_YEARS)].sort_values("year").reset_index(drop=True)
    for name in names:
        X = encode_for_linear(train) if MODELS[name][2] else encode_for_trees(train)
        t = time.time()
        params, cv_mae, _ = tune_or_load(name, X, train[TARGET], retrain=True)
        print(f"{name}: {time.time() - t:.0f}s, CV MAE {cv_mae:.3f}, {params}")
