"""Load the 16 yearly Guàrdia Urbana files and turn them into one clean table.

Each year was published with different column names, encodings, separators
and coordinate systems. This module unifies all of it.
"""
import re
import unicodedata

import numpy as np
import pandas as pd

from .config import RAW_DIR, DISTRICTS, SHIFT_FROM_CATALAN, NEIGHBOURHOOD_ALIASES

# Column name (normalised) -> unified name. The first rule that matches wins.
COLUMN_RULES = [
    ("expedient", "id"),
    ("codi_districte", "district"),
    ("nom_barri", "neighbourhood"),
    ("nom_carrer", "street"),
    ("num_postal", "street_number"),
    ("descripcio_dia_setmana", "weekday_name"),
    ("descripcio_tipus_dia", None),
    ("dia_setmana", None),
    ("nk_any", "year"),
    ("mes_any", "month"),
    ("mes_de_any", "month"),
    ("dia_mes", "day"),
    ("dia_de_mes", "day"),
    ("hora", "hour"),
    ("torn", "shift_ca"),
    ("causa_vianant", "pedestrian_cause"),
    ("morts", "deaths"),
    ("lleus", "minor_injuries"),
    ("greus", "serious_injuries"),
    ("victimes", "victims"),
    ("vehicles", "vehicles"),
    ("utm_x", "utm_x"),
    ("utm_y", "utm_y"),
    ("longitud", "lon"),
    ("latitud", "lat"),
]


def normalise(name: str) -> str:
    """'Número de víctimes' -> 'numero_de_victimes'."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return name.replace("coordenada_utm_", "utm_")


def map_column(raw: str):
    n = normalise(raw)
    if n == "any":                      # 2016 to 2018 use "Any" for the year
        return "year"
    if n.startswith("nom_mes"):
        return None
    if n.startswith("nom_districte"):
        return None                     # rebuilt from the district code
    for key, new in COLUMN_RULES:
        if key in n:
            return new
    return None


def read_raw_file(path) -> pd.DataFrame:
    """Read one yearly file whatever its encoding or separator."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    sep = ";" if text.split("\n", 1)[0].count(";") > 3 else ","
    from io import StringIO
    df = pd.read_csv(StringIO(text), sep=sep, dtype=str)
    renamed = {c: map_column(c) for c in df.columns}
    df = df[[c for c, n in renamed.items() if n]].rename(columns=renamed)
    return df


def load_all(raw_dir=RAW_DIR) -> pd.DataFrame:
    frames = [read_raw_file(p) for p in sorted(raw_dir.glob("accidents_*.csv"))]
    return pd.concat(frames, ignore_index=True)


def to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", "."), errors="coerce")


def fix_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep valid latitude/longitude; otherwise convert UTM ED50 zone 31N.

    Some files swap the X and Y labels, so X is taken as the smaller value.
    """
    from pyproj import Transformer

    lat, lon = to_number(df["lat"]), to_number(df["lon"])
    a, b = to_number(df["utm_x"]), to_number(df["utm_y"])
    x, y = np.fmin(a, b), np.fmax(a, b)

    ok_ll = lat.between(41.30, 41.48) & lon.between(2.05, 2.24)
    ok_utm = x.between(415_000, 440_000) & y.between(4_570_000, 4_595_000)
    need = ~ok_ll & ok_utm

    tr = Transformer.from_crs("EPSG:23031", "EPSG:4326", always_xy=True)
    lon_c, lat_c = tr.transform(x[need].values, y[need].values)
    lat[need], lon[need] = lat_c, lon_c

    good = ok_ll | need
    df["lat"] = lat.where(good)
    df["lon"] = lon.where(good)
    df["coords_converted"] = need
    return df.drop(columns=["utm_x", "utm_y"])


def shift_from_hour(h):
    if 6 <= h < 14:
        return "Morning"
    if 14 <= h < 22:
        return "Afternoon"
    return "Night"


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return the clean accidents table and a small log of what was done."""
    log = {"rows_raw": len(df)}

    for c in ["id", "street", "neighbourhood", "street_number", "shift_ca", "pedestrian_cause"]:
        df[c] = df[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    df["neighbourhood"] = df["neighbourhood"].replace(NEIGHBOURHOOD_ALIASES)   # one official name each

    for c in ["district", "year", "month", "day", "hour",
              "deaths", "minor_injuries", "serious_injuries", "victims", "vehicles"]:
        df[c] = to_number(df[c])

    # 1. duplicates (same case number)
    before = len(df)
    df = df.drop_duplicates(subset="id")
    log["duplicates_removed"] = before - len(df)

    # 2. unknown district (code -1, "Desconegut")
    unknown = ~df["district"].isin(DISTRICTS.keys())
    log["unknown_district"] = int(unknown.sum())
    log["unknown_district_pct"] = round(100 * unknown.mean(), 2)
    df = df[~unknown].copy()
    df["district"] = df["district"].astype(int)
    df["district_name"] = df["district"].map(DISTRICTS)

    # 3. date, weekday and shift rebuilt from the same source in every year
    df["date"] = pd.to_datetime(dict(year=df.year, month=df.month, day=df.day), errors="coerce")
    log["bad_dates_removed"] = int(df["date"].isna().sum())
    df = df[df["date"].notna()].copy()
    df[["year", "month", "day"]] = df[["year", "month", "day"]].astype(int)
    df["weekday"] = df["date"].dt.dayofweek          # 0 = Monday
    df["hour"] = df["hour"].fillna(-1).astype(int)
    shift = df["shift_ca"].map(SHIFT_FROM_CATALAN)
    from_hour = df["hour"].between(0, 23)
    shift = shift.fillna(df.loc[from_hour, "hour"].map(shift_from_hour))
    log["missing_shift_removed"] = int(shift.isna().sum())
    df["shift"] = shift
    df = df[df["shift"].notna()].copy()

    # 4. counts: empty means zero (2024 and 2025 leave blanks)
    for c in ["deaths", "minor_injuries", "serious_injuries", "victims", "vehicles"]:
        df[c] = df[c].fillna(0).astype(int)

    # 5. pedestrian cause in plain English
    df["pedestrian_cause"] = np.where(
        df["pedestrian_cause"].str.contains("No és causa", na=False), "Not the pedestrian",
        np.where(df["pedestrian_cause"].isin(["Desconegut", "nan", ""]), "Unknown", "Pedestrian"))

    # 6. coordinates
    df = fix_coordinates(df)
    log["with_coordinates_pct"] = round(100 * df["lat"].notna().mean(), 2)
    log["coords_converted"] = int(df["coords_converted"].sum())

    cols = ["id", "date", "year", "month", "day", "weekday", "hour", "shift",
            "district", "district_name", "neighbourhood", "street", "street_number",
            "pedestrian_cause", "deaths", "serious_injuries", "minor_injuries",
            "victims", "vehicles", "lat", "lon"]
    df = df[cols].sort_values(["date", "hour"]).reset_index(drop=True)
    log["rows_clean"] = len(df)
    return df, log
