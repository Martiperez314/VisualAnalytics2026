"""Shared settings: paths, names and the train/test split used everywhere."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
GEO_PATH = ROOT / "data" / "geo" / "districts.geojson"
BARRIS_GEO_PATH = ROOT / "data" / "geo" / "barris.geojson"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

CLEAN_PATH = PROCESSED_DIR / "accidents_clean.csv"
TABLE_PATH = PROCESSED_DIR / "model_table.csv"

# Official district codes of Barcelona
DISTRICTS = {
    1: "Ciutat Vella",
    2: "Eixample",
    3: "Sants-Montjuïc",
    4: "Les Corts",
    5: "Sarrià-Sant Gervasi",
    6: "Gràcia",
    7: "Horta-Guinardó",
    8: "Nou Barris",
    9: "Sant Andreu",
    10: "Sant Martí",
}

# Some years spell a neighbourhood differently from the official name (CartoBCN)
NEIGHBOURHOOD_ALIASES = {"el Poble Sec": "el Poble-sec"}

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Guàrdia Urbana shifts: Morning 6 to 14, Afternoon 14 to 22, Night 22 to 6
SHIFTS = ["Morning", "Afternoon", "Night"]
SHIFT_FROM_CATALAN = {"Matí": "Morning", "Tarda": "Afternoon", "Nit": "Night"}

# Time based split: 2020 (lockdown) is left out of training
TRAIN_YEARS = [y for y in range(2010, 2023) if y != 2020]
TEST_YEARS = [2023, 2024, 2025]

# Features given to the models (target = accidents)
FEATURES = ["district", "year", "month", "weekday", "shift", "is_weekend", "n_days"]
CATEGORICAL = ["district", "month", "weekday", "shift"]
TARGET = "accidents"

FEATURE_LABELS = {
    "district": "District",
    "year": "Year",
    "month": "Month",
    "weekday": "Weekday",
    "shift": "Time slot",
    "is_weekend": "Weekend",
    "n_days": "Days in month",
}
