import plotly.express as px
import streamlit as st

from utils import setup, accidents, metrics, best_model, clean_layout, ACCENT, GREY

setup("Barcelona road safety")

st.title("Barcelona road safety")
st.markdown("#### Forecasting and explaining traffic accidents per district and time")
st.markdown(
    "<p class='note'>Mauro Paniagua Suetta and Martí Pérez Rodríguez &nbsp;|&nbsp; Visual Analytics, UPF</p>",
    unsafe_allow_html=True)

df = accidents()
m = metrics()
best = best_model()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accidents analysed", f"{len(df):,}")
c2.metric("Years of records", f"{df.year.min()} to {df.year.max()}")
c3.metric("Districts", "10")
c4.metric(f"Error of the best model ({best})", f"{m.loc[best, 'MAE']:.2f} accidents")

st.divider()

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.subheader("Why this project")
    st.write(
        "The Guàrdia Urbana handles every traffic accident in Barcelona. If we know where and "
        "when accidents are more likely, the City Council can plan patrols and resources better.")
    st.subheader("Our two questions")
    st.markdown(
        "**Q1.** How many accidents can each district expect in a given month, weekday and time slot?\n\n"
        "**Q2.** Which factors explain that number the most: place, hour, day, season or year?")
    st.subheader("How we answer them")
    st.markdown(
        "1. **The data:** 16 yearly files from Open Data BCN, cleaned and joined.\n"
        "2. **Which model:** four regression models trained on 2010 to 2022 (without 2020) "
        "and tested on 2023 to 2025.\n"
        "3. **Forecast:** a map with the expected accidents for any situation.\n"
        "4. **Why:** SHAP explains every model, globally and for a single forecast.")

with right:
    per_year = df.groupby("year").size().reset_index(name="accidents")
    per_year["period"] = per_year["year"].map(
        lambda y: "Test" if y >= 2023 else ("Excluded" if y == 2020 else "Train"))
    fig = px.bar(per_year, x="year", y="accidents", color="period",
                 color_discrete_map={"Train": ACCENT, "Test": "#7ea6cf", "Excluded": GREY},
                 title="Accidents per year and how we use each year")
    fig.update_layout(legend_title_text="", xaxis_title="", yaxis_title="Accidents",
                      xaxis=dict(tickmode="linear", dtick=1))
    st.plotly_chart(clean_layout(fig, 400), width="stretch")
    st.caption("2020 is left out of training: lockdown made it an exceptional year, not a pattern.")

st.info("Use the pages on the left in order: The data, Which model, Forecast, Why.")
st.caption("Source: Open Data BCN, Accidents gestionats per la Guàrdia Urbana a la ciutat de Barcelona (2010 to 2025).")
