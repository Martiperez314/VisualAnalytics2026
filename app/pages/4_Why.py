import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

from utils import setup, model, table, best_model, clean_layout, MODEL_NAMES, ACCENT, SCALE
from src.config import TEST_YEARS, TRAIN_YEARS, FEATURES, FEATURE_LABELS
from src.xai import explain

setup("Why")
st.title("Why? What drives the number of accidents")
st.markdown(
    "<p class='note'>SHAP gives each factor its fair share of every prediction (Shapley values from game "
    "theory). Averaging over many predictions tells us which factors matter most for each model.</p>",
    unsafe_allow_html=True)

tab = table()
best = best_model()


@st.cache_data(show_spinner="Computing SHAP values...")
def global_shap(name: str, n: int = 600):
    sample = tab[tab.year.isin(TEST_YEARS)].sample(n, random_state=0)
    background = tab[tab.year.isin(TRAIN_YEARS)].sample(300, random_state=0)
    e = explain(name, model(name), sample, background)
    return e.values, e.base_values, e.data, e.feature_names


def as_explanation(name):
    v, b, d, f = global_shap(name)
    return shap.Explanation(values=v, base_values=b, data=d, feature_names=f)


# 1. Compare models
st.subheader("Do the four models agree?")
imp = pd.DataFrame({n: np.abs(global_shap(n)[0]).mean(axis=0) for n in MODEL_NAMES},
                   index=[FEATURE_LABELS[f] for f in FEATURES])
share = (imp / imp.sum() * 100).round(1)
order = share[best].sort_values(ascending=False).index
fig = px.imshow(share.loc[order], text_auto=".0f", color_continuous_scale=SCALE, aspect="auto",
                labels=dict(color="% of importance"), title="Share of importance of each factor (mean |SHAP|), in %")
fig.update_xaxes(side="top", title="")
st.plotly_chart(clean_layout(fig, 360), width="stretch")
st.markdown(
    "**Reading it.** The four models agree: **where** (district) and **when in the day** (time slot) explain "
    "about two thirds of the forecast. Next comes the type of day (weekday and weekend together). The tree models "
    "also use the year to learn the lower level of accidents after 2020. Month and the number of days in the "
    "month only fine-tune the number.")

st.divider()

# 2. One model in detail
st.subheader("One model in detail")
name = st.selectbox("Model to explain", MODEL_NAMES, index=MODEL_NAMES.index(best))
e = as_explanation(name)

c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown("**Global importance**")
    shap.plots.bar(e, max_display=7, show=False)
    plt.gcf().set_size_inches(7, 4.2)
    st.pyplot(plt.gcf(), width="stretch")
    plt.close("all")
    st.caption("Average size of the effect of each factor, in accidents.")
with c2:
    st.markdown("**Direction of the effect**")
    shap.plots.beeswarm(e, max_display=7, show=False)
    plt.gcf().set_size_inches(7, 4.2)
    st.pyplot(plt.gcf(), width="stretch")
    plt.close("all")
    st.caption("Each dot is one prediction. Right means more accidents. Colour is the value of the factor "
               "(time slot: 0 morning, 1 afternoon, 2 night; weekday: 0 Monday to 6 Sunday; district: official code, "
               "Eixample is 2).")

st.markdown("**How one factor changes the forecast**")
labels = e.feature_names
f = st.selectbox("Factor", labels, index=labels.index("Weekday"))
c1, c2 = st.columns([1.3, 1], gap="large")
with c1:
    shap.plots.scatter(e[:, f], color=e, show=False)
    plt.gcf().set_size_inches(7, 3.8)
    st.pyplot(plt.gcf(), width="stretch")
    plt.close("all")
with c2:
    st.markdown(
        "Each dot is one prediction: the value of the factor (x) against how many accidents it adds or "
        "removes (y). The colour shows the factor it interacts with most. When the dots spread vertically "
        "for the same x, the effect depends on other factors (an interaction).")
    if name == "Ridge":
        st.info("Ridge is linear: each value of a factor always adds the same amount, so there are no interactions.")

with st.expander("Why SHAP and not something else?"):
    st.markdown(
        "* It works for every model (Ridge with LinearExplainer, the trees with TreeExplainer), so we can compare them.\n"
        "* It is **local and global**: one forecast on the Forecast page, the whole model here.\n"
        "* Its values add up exactly to the prediction (efficiency), which makes the waterfall easy to read.\n"
        "* Ridge uses one column per district, month, weekday and time slot. We add those SHAP values back "
        "into one value per factor (additivity), so all four models are explained with the same seven factors.")
