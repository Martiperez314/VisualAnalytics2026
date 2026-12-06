import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (setup, metrics, test_predictions, best_model, clean_layout, MODEL_NAMES,
                   ACCENT, GREY, INK)

setup("Which model")
st.title("Which model predicts best?")
st.markdown(
    "<p class='note'>Target: number of accidents in one district, month, weekday and time slot "
    "(for example: Eixample, October 2024, Fridays, afternoon). Trained on 2010 to 2022 without 2020, "
    "tested on 2023 to 2025, which the models never saw.</p>", unsafe_allow_html=True)

m = metrics()
best = best_model()
pred = test_predictions()

c1, c2 = st.columns([1, 1.3], gap="large")
with c1:
    st.subheader("Four models, from simple to powerful")
    st.markdown(
        "* **Ridge:** a straight line with a penalty that keeps it simple. Our baseline.\n"
        "* **Decision Tree:** a set of if/then rules.\n"
        "* **Random Forest:** many trees on random samples, averaged (bagging).\n"
        "* **LightGBM:** trees built one after another, each fixing the errors of the previous ones (boosting).\n\n"
        "Each model was tuned with a random search of 20 combinations and 5 folds.")
    table = m.rename(columns={"R2": "R²"}).round(3)
    st.dataframe(table.style.highlight_min(subset=["MAE", "RMSE"], color="#dbe7f3")
                 .highlight_max(subset=["R²"], color="#dbe7f3").format("{:.3f}"),
                 width="stretch")
    st.caption("MAE: average error in accidents. RMSE: punishes big errors more. "
               "R²: share of the variation explained (1 is perfect).")
with c2:
    fig = go.Figure(go.Bar(x=m.index, y=m["MAE"], marker_color=[ACCENT if i == best else GREY for i in m.index],
                           text=[f"{v:.2f}" for v in m["MAE"]], textposition="outside"))
    fig.update_layout(title="Average error per cell on 2023 to 2025 (MAE, lower is better)",
                      yaxis_title="Accidents", yaxis_range=[0, m["MAE"].max() * 1.25])
    st.plotly_chart(clean_layout(fig, 420), width="stretch")

st.divider()
st.subheader("Look inside one model")
name = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best))
col = f"pred_{name}"

c1, c2 = st.columns(2, gap="large")
with c1:
    monthly = pred.groupby(["year", "month"])[["accidents", col]].sum().reset_index()
    monthly["when"] = monthly["month"].astype(str).str.zfill(2) + "/" + monthly["year"].astype(str)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=monthly["when"], y=monthly["accidents"], name="Real", line=dict(color=INK, width=2.5)))
    fig.add_trace(go.Scatter(x=monthly["when"], y=monthly[col], name="Predicted", line=dict(color=ACCENT, dash="dash")))
    fig.update_layout(title="Whole city, accidents per month", yaxis_title="Accidents",
                      legend=dict(orientation="h", y=1.12, x=0))
    st.plotly_chart(clean_layout(fig, 380), width="stretch")
with c2:
    fig = px.scatter(pred, x="accidents", y=col, opacity=0.25,
                     title="Each dot is one cell: predicted against real",
                     labels={"accidents": "Real accidents", col: "Predicted"})
    fig.update_traces(marker=dict(color=ACCENT, size=5))
    top = pred["accidents"].max()
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", showlegend=False,
                             line=dict(color=GREY, dash="dot")))
    st.plotly_chart(clean_layout(fig, 380), width="stretch")

err = pred.assign(error=(pred[col] - pred["accidents"]).abs()).groupby("district_name")["error"].mean().sort_values()
fig = px.bar(x=err.values, y=err.index, orientation="h", title="Average error per district")
fig.update_traces(marker_color=ACCENT, texttemplate="%{x:.2f}", textposition="outside")
fig.update_layout(xaxis_title="MAE (accidents)", yaxis_title="")
st.plotly_chart(clean_layout(fig, 360), width="stretch")
st.markdown(
    "**Reading it.** The error is larger where there are more accidents (Eixample), simply because the "
    "numbers are bigger there. The monthly line shows that the model follows the seasons, including the August drop.")
