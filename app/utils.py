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


def district_map(values: pd.Series, label: str, fmt: str = "{:.0f}", height: int = 560):
    """Square map of the Barcelona districts coloured by `values` (indexed by district code).

    Drawn with plain shapes on x/y axes (longitude, latitude) so the map fills a square
    frame and needs no internet.
    """
    lo, hi = float(values.min()), float(values.max())
    norm = lambda v: 0.0 if hi == lo else (v - lo) / (hi - lo)
    colors = px.colors.sample_colorscale(SCALE, [norm(v) for v in values.values])
    color_of = dict(zip(values.index, colors))
    fig = go.Figure()
    for feat in geojson()["features"]:
        code = feat["properties"]["district"]
        if code not in values.index:
            continue
        geom = feat["geometry"]
        polygons = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for k, poly in enumerate(polygons):
            ring = poly[0]
            fig.add_trace(go.Scatter(
                x=[p[0] for p in ring], y=[p[1] for p in ring], mode="lines", fill="toself",
                fillcolor=color_of[code], line=dict(color="white", width=1.5), hoveron="fills",
                name=DISTRICTS[code], text=f"{DISTRICTS[code]}: {values[code]:.1f}", hoverinfo="text",
                showlegend=False))
    c = centroids().loc[values.index]
    fig.add_trace(go.Scatter(
        x=c["lon"], y=c["lat"], mode="text", hoverinfo="skip", showlegend=False,
        text=[fmt.format(v) for v in values.values],
        textfont=dict(size=14, color="#8c8c8c", family="Arial Black")))
    fig.add_trace(go.Scatter(   # invisible trace that only draws the colour bar
        x=[None], y=[None], mode="markers", hoverinfo="skip", showlegend=False,
        marker=dict(colorscale=SCALE, cmin=lo, cmax=hi, color=[lo], showscale=True,
                    colorbar=dict(title=label, thickness=12, len=0.7))))
    # square frame: 1 degree of latitude is 1/cos(lat) times longer than 1 of longitude here
    ratio = 1 / np.cos(np.radians(41.39))
    x0, x1, y0, y1 = 2.05, 2.235, 41.315, 41.47
    half = max(x1 - x0, (y1 - y0) * ratio) / 2 * 1.04
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    fig.update_xaxes(visible=False, range=[cx - half, cx + half], constrain="domain")
    fig.update_yaxes(visible=False, range=[cy - half / ratio, cy + half / ratio],
                     scaleanchor="x", scaleratio=ratio, constrain="domain")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white",
                      hoverlabel=dict(bgcolor="white"))
    return fig


def clean_layout(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      plot_bgcolor="white", font=dict(color=INK),
                      xaxis=dict(gridcolor="#eceff2"), yaxis=dict(gridcolor="#eceff2"))
    return fig
