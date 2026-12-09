import plotly.express as px
import pydeck as pdk
import streamlit as st

from utils import (setup, accidents, barris, district_map, district_map_animated, clean_layout, WEEKDAYS, MONTHS, DISTRICTS,
                   SCALE, ACCENT)

setup("The data")
st.title("The data")
st.markdown(
    "<p class='note'>141,000 accidents recorded by the Guàrdia Urbana. Each one has a place, a date, "
    "an hour and the people involved.</p>", unsafe_allow_html=True)

df = accidents()

# Map over time
st.subheader("Where do accidents happen, year after year?")
c1, c2, c3 = st.columns([2.6, 1.3, 1])
year = c1.slider("Year", int(df.year.min()), int(df.year.max()), 2019)
view = c2.radio("Show", ["Map", "Play all years", "Every accident"], horizontal=True)
detail = c3.radio("Detail", ["Districts", "Neighbourhoods"], horizontal=True,
                  disabled=view == "Every accident")
sel = df[df.year == year]
level, key = ("district", "district") if detail == "Districts" else ("barri", "neighbourhood")

# accidents per year and area; one colour scale for all years so colours are comparable
areas = list(DISTRICTS.keys()) if level == "district" else list(barris().index)
per_year = df.groupby(["year", key]).size().unstack(fill_value=0).reindex(columns=areas, fill_value=0)
vmin, vmax = float(per_year.min().min()), float(per_year.max().max())

left, right = st.columns([1.6, 1], gap="large")
with left:
    if view == "Map":
        st.plotly_chart(district_map(per_year.loc[year], "Accidents", vmin=vmin, vmax=vmax, level=level),
                        width="stretch")
    elif view == "Play all years":
        st.plotly_chart(district_map_animated(per_year, "Accidents", level=level), width="stretch")
        st.caption("Press Play to go through 2010 to 2025, or drag the slider. The colour scale is the same "
                   "for every year, so a darker colour always means more accidents.")
    else:
        pts = sel.dropna(subset=["lat", "lon"])[["lat", "lon"]]
        layer = pdk.Layer("HexagonLayer", data=pts, get_position="[lon, lat]", radius=120,
                          elevation_scale=4, extruded=True, coverage=0.9,
                          color_range=[[222, 235, 247], [198, 219, 239], [158, 202, 225],
                                       [107, 174, 214], [49, 130, 189], [8, 81, 156]])
        st.pydeck_chart(pdk.Deck(layers=[layer], map_style=None, initial_view_state=pdk.ViewState(
            latitude=41.395, longitude=2.165, zoom=11.2, pitch=40)), height=460)
with right:
    span = df if view == "Play all years" else sel
    period = "2010 to 2025" if view == "Play all years" else str(year)
    if level == "district" or view == "Every accident":
        share = span.groupby("district_name").size().sort_values(ascending=True)
        title, x_max = f"Share of the {len(span):,} accidents in {period}", 35
    else:
        share = span.groupby("neighbourhood").size().nlargest(15).sort_values(ascending=True)
        title, x_max = f"Top 15 neighbourhoods, {len(span):,} accidents in {period}", 14
    fig = px.bar(x=share.values / len(span) * 100, y=share.index, orientation="h", title=title)
    fig.update_traces(marker_color=ACCENT, texttemplate="%{x:.1f}%", textposition="outside")
    fig.update_layout(xaxis_title="% of accidents", yaxis_title="", xaxis_range=[0, x_max * 1.15])
    st.plotly_chart(clean_layout(fig, 460), width="stretch")

st.markdown(
    "**What we see.** Eixample has almost 3 out of 10 accidents every single year. The ranking of the "
    "districts barely changes in 16 years, which is good news for a model: place is a stable pattern. "
    "In the accident view the busiest spots follow the big roads: Diagonal, Gran Via, Meridiana and the Rondes. "
    "At neighbourhood level, la Dreta de l'Eixample stands out: about 1 in 9 accidents of the whole city.")

st.divider()

# When
st.subheader("When do accidents happen?")
c1, c2 = st.columns([1.6, 1], gap="large")
with c1:
    hw = df[df.hour.between(0, 23)].pivot_table(index="weekday", columns="hour", values="id", aggfunc="count")
    hw.index = WEEKDAYS
    fig = px.imshow(hw, color_continuous_scale=SCALE, aspect="auto",
                    labels=dict(x="Hour of the day", y="", color="Accidents"),
                    title="Accidents by hour and weekday, 2010 to 2025")
    st.plotly_chart(clean_layout(fig, 380), width="stretch")
with c2:
    by_m = df[df.year != 2020].groupby(["year", "month"]).size().groupby("month").mean()
    fig = px.bar(x=[m[:3] for m in MONTHS], y=by_m.values, title="Average accidents per month")
    fig.update_traces(marker_color=ACCENT)
    fig.update_layout(xaxis_title="", yaxis_title="Accidents")
    st.plotly_chart(clean_layout(fig, 380), width="stretch")

st.markdown(
    "**What we see.** Working days follow the rhythm of the city: going to work (8 to 9), lunchtime "
    "(13 to 15) and going home (18). Friday at 14 is the worst hour of the week and Sunday the calmest day. "
    "August drops by a quarter because many people leave the city.")

with st.expander("How the data was cleaned"):
    st.markdown(
        "* 16 yearly files with different column names, encodings and separators were joined into one table.\n"
        "* 40 duplicated case numbers removed.\n"
        "* 393 accidents with unknown district removed (0.3% of the data).\n"
        "* Date, weekday and time slot rebuilt the same way for every year.\n"
        "* 2010 to 2015 only had UTM ED50 coordinates: converted to latitude and longitude.\n"
        "* Empty victim and vehicle counts (2024 and 2025) set to zero.")
