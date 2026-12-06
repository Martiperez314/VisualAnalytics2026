"""Shared loaders and chart helpers for the Streamlit pages."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (CLEAN_PATH, TABLE_PATH, GEO_PATH, MODELS_DIR, PROCESSED_DIR,
                        DISTRICTS, MONTHS, WEEKDAYS, SHIFTS, TRAIN_YEARS, TEST_YEARS)
from src.models import MODELS, load

MODEL_NAMES = list(MODELS.keys())
INK = "#1f2a36"
ACCENT = "#1f4e79"
GREY = "#9aa3ad"
SCALE = "Blues"


def setup(title: str):
    st.set_page_config(page_title=title, page_icon=None, layout="wide")
    st.markdown(
        """<style>
        .block-container{padding-top:2.2rem;max-width:1250px}
        h1{font-weight:700;letter-spacing:-0.5px}
        div[data-testid="stMetricValue"]{font-size:1.9rem}
        .note{color:#5b6670;font-size:0.95rem}
        </style>""",
        unsafe_allow_html=True,
    )


@st.cache_data
def accidents() -> pd.DataFrame:
    return pd.read_csv(CLEAN_PATH, parse_dates=["date"])


@st.cache_data
def table() -> pd.DataFrame:
    return pd.read_csv(TABLE_PATH)


@st.cache_data
def test_predictions() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "test_predictions.csv")


@st.cache_data
def metrics() -> pd.DataFrame:
    return pd.read_csv(MODELS_DIR / "test_metrics.csv", index_col=0)


@st.cache_data
def geojson() -> dict:
    with open(GEO_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def centroids() -> pd.DataFrame:
    """District label positions: the average point of its accidents."""
    df = accidents().dropna(subset=["lat", "lon"])
    return df.groupby("district")[["lat", "lon"]].median()


@st.cache_resource
def model(name: str):
    return load(name)


def best_model() -> str:
    return metrics()["MAE"].idxmin()


def district_map(values: pd.Series, label: str, fmt: str = "{:.0f}", height: int = 460):
    """Choropleth of Barcelona districts. `values` is indexed by district code."""
    df = pd.DataFrame({"district": values.index, "value": values.values})
    df["name"] = df["district"].map(DISTRICTS)
    fig = px.choropleth(
        df, geojson=geojson(), locations="district", featureidkey="properties.district",
        color="value", color_continuous_scale=SCALE, hover_name="name",
        hover_data={"district": False, "value": ":.1f"}, labels={"value": label})
    c = centroids().loc[df["district"]]
    fig.add_trace(go.Scattergeo(
        lat=c["lat"], lon=c["lon"], mode="text", hoverinfo="skip", showlegend=False,
        text=[fmt.format(v) for v in df["value"]],
        textfont=dict(size=13, color=INK, family="Arial Black")))
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_traces(marker_line_color="white", marker_line_width=1.5, selector=dict(type="choropleth"))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0),
                      coloraxis_colorbar=dict(title=label, thickness=12, len=0.7))
    return fig


def clean_layout(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      plot_bgcolor="white", font=dict(color=INK),
                      xaxis=dict(gridcolor="#eceff2"), yaxis=dict(gridcolor="#eceff2"))
    return fig
