"""Build the modelling table: one row per district, year, month, weekday and time slot."""
import calendar
import itertools

import pandas as pd

from .config import DISTRICTS, SHIFTS, FEATURES, CATEGORICAL, TARGET


def days_in_month_by_weekday(year: int, month: int, weekday: int) -> int:
    """How many Mondays (or Tuesdays...) a given month has: 4 or 5."""
    cal = calendar.monthcalendar(year, month)
    return sum(1 for week in cal if week[weekday] != 0)


def build_table(clean: pd.DataFrame) -> pd.DataFrame:
    """Count accidents per cell and keep the cells with zero accidents too."""
    keys = ["district", "year", "month", "weekday", "shift"]
    counts = clean.groupby(keys).size().rename(TARGET).reset_index()

    years = sorted(clean["year"].unique())
    grid = pd.DataFrame(
        list(itertools.product(DISTRICTS.keys(), years, range(1, 13), range(7), SHIFTS)),
        columns=keys)
    table = grid.merge(counts, on=keys, how="left").fillna({TARGET: 0})
    table[TARGET] = table[TARGET].astype(int)

    table["is_weekend"] = (table["weekday"] >= 5).astype(int)
    table["n_days"] = [days_in_month_by_weekday(y, m, w)
                       for y, m, w in zip(table.year, table.month, table.weekday)]
    table["district_name"] = table["district"].map(DISTRICTS)
    return table


def encode_for_trees(df: pd.DataFrame) -> pd.DataFrame:
    """Trees split on numbers: shift becomes 0, 1, 2 (Morning, Afternoon, Night)."""
    X = df[FEATURES].copy()
    X["shift"] = X["shift"].map({s: i for i, s in enumerate(SHIFTS)})
    return X


def encode_for_linear(df: pd.DataFrame) -> pd.DataFrame:
    """Ridge needs one-hot columns for categories (no fake order between districts)."""
    X = encode_for_trees(df)
    levels = {"district": list(DISTRICTS.keys()), "month": list(range(1, 13)),
              "weekday": list(range(7)), "shift": list(range(len(SHIFTS)))}
    for c in CATEGORICAL:      # fixed levels so train, test and app get the same columns
        X[c] = pd.Categorical(X[c], categories=levels[c])
    return pd.get_dummies(X, columns=CATEGORICAL, dtype=int)


def linear_columns_to_features(columns) -> dict:
    """Map each one-hot column back to the original feature (for grouped SHAP)."""
    out = {}
    for c in columns:
        base = next((f for f in CATEGORICAL if c.startswith(f + "_")), c)
        out[c] = base
    return out
