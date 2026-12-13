"""Streamlit entrypoint for the diabetes classification workbench."""

import streamlit as st

from src import ui
from views import eda, model_lab, overview, predict

PAGES = [
    st.Page(
        overview.render,
        title="Overview",
        icon=":material/dashboard:",
        url_path="overview",
        default=True,
    ),
    st.Page(eda.render, title="Exploratory analysis", icon=":material/scatter_plot:", url_path="eda"),
    st.Page(model_lab.render, title="Model lab", icon=":material/model_training:", url_path="models"),
    st.Page(predict.render, title="Risk scorer", icon=":material/monitor_heart:", url_path="score"),
]


def main() -> None:
    st.set_page_config(
        page_title="Diabetes Insight",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ui.apply_theme()

    # The built-in nav is hidden so the brand lockup can sit above the links.
    navigation = st.navigation(PAGES, position="hidden")

    with st.sidebar:
        ui.sidebar_brand()
        st.write("")
        for page in PAGES:
            st.page_link(page)
        st.write("")
        st.caption("10,000 synthetic patient records · scikit-learn pipeline")

    navigation.run()


main()

# .venv/bin/python -m streamlit run app.py