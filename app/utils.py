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

from src.config import (CLEAN_PATH, TABLE_PATH, GEO_PATH, BARRIS_GEO_PATH, MODELS_DIR, PROCESSED_DIR,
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
def barris_geojson() -> dict:
    with open(BARRIS_GEO_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def barris() -> pd.DataFrame:
    """The 73 neighbourhoods: name (index), official code, district, and label position."""
    rows = [f["properties"] for f in barris_geojson()["features"]]
    out = pd.DataFrame(rows).set_index("name")
    pos = accidents().dropna(subset=["lat", "lon"]).groupby("neighbourhood")[["lat", "lon"]].median()
    return out.join(pos)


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


def _map_traces(values: pd.Series, lo: float, hi: float, fmt: str, level: str = "district") -> list:
    """Polygons coloured on the [lo, hi] scale, plus the number labels.

    level="district": `values` indexed by district code. level="barri": indexed by neighbourhood name.
    Always returns the traces in the same order, so they can be reused as animation frames.
    """
    norm = lambda v: 0.0 if hi == lo else min(max((v - lo) / (hi - lo), 0.0), 1.0)
    if level == "district":
        features, key, title = geojson()["features"], "district", lambda k: DISTRICTS[k]
        pos, text_size = centroids(), 14
    else:
        features, key = barris_geojson()["features"], "name"
        title = lambda k: f"{k} ({DISTRICTS[int(barris().loc[k, 'district'])]})"
        pos, text_size = barris(), 9
    traces = []
    for feat in features:
        code = feat["properties"][key]
        if code not in values.index:
            continue
        color = px.colors.sample_colorscale(SCALE, [norm(values[code])])[0]
        geom = feat["geometry"]
        polygons = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polygons:
            ring = poly[0]
            traces.append(go.Scatter(
                x=[p[0] for p in ring], y=[p[1] for p in ring], mode="lines", fill="toself",
                fillcolor=color, line=dict(color="white", width=1.5 if level == "district" else 0.6),
                hoveron="fills", name=title(code), text=f"{title(code)}: {values[code]:.1f}",
                hoverinfo="text", showlegend=False))
    c = pos.loc[values.index]
    traces.append(go.Scatter(
        x=c["lon"], y=c["lat"], mode="text", hoverinfo="skip", showlegend=False,
        text=[fmt.format(v) for v in values.values],
        textfont=dict(size=text_size, color="#8c8c8c", family="Arial Black")))
    return traces


def _district_borders() -> go.Scatter:
    """District outlines only (no fill), drawn on top of the neighbourhood map for orientation."""
    xs, ys = [], []
    for feat in geojson()["features"]:
        geom = feat["geometry"]
        polygons = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polygons:
            xs += [p[0] for p in poly[0]] + [None]
            ys += [p[1] for p in poly[0]] + [None]
    return go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#4a4a4a", width=1.6),
                      hoverinfo="skip", showlegend=False)


def _map_frame(fig, lo: float, hi: float, label: str, height: int):
    """Colour bar and the square frame shared by the static and the animated map."""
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


def district_map(values: pd.Series, label: str, fmt: str = "{:.0f}", height: int = 560,
                 vmin: float = None, vmax: float = None, level: str = "district"):
    """Square map of the Barcelona districts coloured by `values` (indexed by district code).

    Drawn with plain shapes on x/y axes (longitude, latitude) so the map fills a square
    frame and needs no internet. Pass vmin/vmax to fix the colour scale (e.g. across years).
    With level="barri", `values` is indexed by neighbourhood name and district borders are drawn on top.
    """
    lo = float(values.min()) if vmin is None else vmin
    hi = float(values.max()) if vmax is None else vmax
    fig = go.Figure(_map_traces(values, lo, hi, fmt, level))
    if level == "barri":
        fig.add_trace(_district_borders())
    return _map_frame(fig, lo, hi, label, height)


def district_map_animated(values: pd.DataFrame, label: str, fmt: str = "{:.0f}", height: int = 600,
                          frame_ms: int = 900, level: str = "district"):
    """Animated district map: `values` has one row per frame (e.g. year) and one column per district
    (or per neighbourhood name with level="barri").

    The colour scale is fixed to the minimum and maximum of the whole table, so colours can be
    compared between frames. The animation runs in the browser (Play button and slider).
    """
    lo, hi = float(values.min().min()), float(values.max().max())
    steps = list(values.index)
    first = _map_traces(values.iloc[0], lo, hi, fmt, level)
    n = len(first)
    fig = go.Figure(first)
    if level == "barri":
        fig.add_trace(_district_borders())   # not part of the frames: it never changes
    fig.frames = [go.Frame(data=_map_traces(values.loc[s], lo, hi, fmt, level), name=str(s),
                           traces=list(range(n)),
                           layout=dict(title=dict(text=f"<b>{s}</b>  ·  {values.loc[s].sum():,.0f} accidents")))
                  for s in steps]
    play = dict(frame=dict(duration=frame_ms, redraw=True), transition=dict(duration=0), fromcurrent=True)
    fig.update_layout(
        title=dict(text=f"<b>{steps[0]}</b>  ·  {values.iloc[0].sum():,.0f} accidents", x=0.02, y=0.97,
                   font=dict(size=20)),
        updatemenus=[dict(type="buttons", direction="left", x=1.0, y=1.0, xanchor="right", yanchor="bottom",
                          pad=dict(b=4), showactive=False, buttons=[
                              dict(label="▶ Play", method="animate", args=[None, play]),
                              dict(label="❚❚ Pause", method="animate",
                                   args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False),
                                                      transition=dict(duration=0))])])],
        sliders=[dict(active=0, x=0.0, y=0.0, len=1.0, xanchor="left", yanchor="top", pad=dict(t=10),
                      currentvalue=dict(visible=False),
                      steps=[dict(label=str(s), method="animate",
                                  args=[[str(s)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                       transition=dict(duration=0))])
                             for s in steps])])
    fig = _map_frame(fig, lo, hi, label, height)
    fig.update_layout(margin=dict(l=0, r=0, t=60, b=60))
    return fig


def clean_layout(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      plot_bgcolor="white", font=dict(color=INK),
                      xaxis=dict(gridcolor="#eceff2"), yaxis=dict(gridcolor="#eceff2"))
    return fig
