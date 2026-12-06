import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from utils import (setup, model, table, best_model, district_map, MODEL_NAMES, DISTRICTS,
                   MONTHS, WEEKDAYS, SHIFTS, TRAIN_YEARS)
from src.features import days_in_month_by_weekday
from src.xai import explain, predict
from src.config import FEATURE_LABELS

setup("Forecast")
st.title("Forecast: how many accidents to expect?")
st.markdown("<p class='note'>Choose a situation. The map shows the accidents expected in each district "
            "for that month, weekday and time slot.</p>", unsafe_allow_html=True)

tab = table()
best = best_model()

c = st.columns(5)
year = c[0].selectbox("Year", [2023, 2024, 2025, 2026], index=2)
month = c[1].selectbox("Month", range(1, 13), index=9, format_func=lambda m: MONTHS[m - 1])
weekday = c[2].selectbox("Weekday", range(7), index=4, format_func=lambda d: WEEKDAYS[d])
shift = c[3].selectbox("Time slot", SHIFTS, index=1,
                       format_func=lambda s: {"Morning": "Morning (6 to 14)", "Afternoon": "Afternoon (14 to 22)",
                                              "Night": "Night (22 to 6)"}[s])
name = c[4].selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best))

n_days = days_in_month_by_weekday(year, month, weekday)
rows = pd.DataFrame({"district": list(DISTRICTS.keys()), "year": year, "month": month, "weekday": weekday,
                     "shift": shift, "is_weekend": int(weekday >= 5), "n_days": n_days})
rows["district_name"] = rows["district"].map(DISTRICTS)
mdl = model(name)
rows["expected"] = predict(name, mdl, rows)

real = tab[(tab.year == year) & (tab.month == month) & (tab.weekday == weekday) & (tab["shift"] == shift)]
rows = rows.merge(real[["district", "accidents"]], on="district", how="left")

when = f"{WEEKDAYS[weekday]}s of {MONTHS[month - 1]} {year}, {shift.lower()}"
left, right = st.columns([1.6, 1], gap="large")
with left:
    st.plotly_chart(district_map(rows.set_index("district")["expected"], "Expected", "{:.1f}"),
                    width="stretch")
with right:
    st.metric(f"Expected in the whole city", f"{rows.expected.sum():.0f} accidents",
              help=f"{when}. This month has {n_days} {WEEKDAYS[weekday]}s.")
    show = rows[["district_name", "expected", "accidents"]].rename(
        columns={"district_name": "District", "expected": "Expected", "accidents": "Real"})
    show = show.sort_values("Expected", ascending=False).set_index("District")
    if year == 2026:
        show = show.drop(columns="Real")
        st.caption("2026 has no real data yet: this is a pure forecast.")
    st.dataframe(show.style.format("{:.1f}", na_rep=""), width="stretch", height=390)

st.divider()
st.subheader("Why does the model expect this number?")
d = st.selectbox("District to explain", list(DISTRICTS.keys()), index=1, format_func=lambda k: DISTRICTS[k])
row = rows[rows.district == d]
background = tab[tab.year.isin(TRAIN_YEARS)].sample(300, random_state=0)
exp = explain(name, mdl, row, background)[0]
exp.display_data = [DISTRICTS[d], year, MONTHS[month - 1], WEEKDAYS[weekday], shift,
                    "yes" if weekday >= 5 else "no", n_days]

c1, c2 = st.columns([1.4, 1], gap="large")
with c1:
    fig = plt.figure()
    shap.plots.waterfall(exp, max_display=8, show=False)
    plt.gcf().set_size_inches(8, 4.4)
    st.pyplot(plt.gcf(), width="stretch")
    plt.close("all")
with c2:
    contrib = pd.Series(exp.values, index=exp.feature_names).sort_values(key=abs, ascending=False)
    up = [f"{k.lower()} (+{v:.1f})" for k, v in contrib.items() if v > 0.05][:3]
    down = [f"{k.lower()} ({v:.1f})" for k, v in contrib.items() if v < -0.05][:3]
    st.markdown(f"**{DISTRICTS[d]}, {when}**")
    st.markdown(
        f"An average cell has **{exp.base_values:.1f}** accidents. For this one the {name} model expects "
        f"**{exp.base_values + exp.values.sum():.1f}**.")
    if up:
        st.markdown("Pushing it up: " + ", ".join(up) + ".")
    if down:
        st.markdown("Pulling it down: " + ", ".join(down) + ".")
    st.caption("How to read it: start at the average (bottom), each bar adds or removes accidents, and the "
               "top is the forecast. Red raises the number, blue lowers it. These are SHAP values: the fair "
               "share of each factor in the prediction.")
