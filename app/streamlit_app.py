"""Member 6 Streamlit entry point for the foundation and future deployment."""

import logging
import pickle

import streamlit as st

from src.config import load_config, repo_path
from src.data import CATEGORY_CODES, CHOICES, COUNTS, RATES, SESSION_COLUMNS
from src.predict import load_pipeline, predict_purchase
from src.segmentation import assign_segment


LOGGER = logging.getLogger(__name__)


def main() -> None:
    st.set_page_config(page_title="E-Commerce Purchase Prediction")
    st.title("E-Commerce Purchase Prediction")
    st.caption("Estimate purchase likelihood and assign a segment from a recorded session.")

    artifacts = load_config()["artifacts"]
    purchase_path = repo_path(artifacts["purchase_pipeline"])
    segment_path = repo_path(artifacts["segment_pipeline"])
    ready = purchase_path.is_file() and segment_path.is_file()
    if not ready:
        st.info("Scoring is pending the team's fitted purchase and segmentation pipelines.")

    session = {}
    with st.form("session"):
        for column in SESSION_COLUMNS:
            if column in CHOICES:
                value = st.selectbox(column, CHOICES[column])
            elif column == "Weekend":
                value = st.checkbox(column)
            elif column in CATEGORY_CODES:
                value = st.number_input(column, min_value=1, step=1)
            elif column in COUNTS:
                value = st.number_input(column, min_value=0, step=1)
            elif column in RATES:
                value = st.number_input(column, min_value=0.0, max_value=1.0)
            else:
                value = st.number_input(column, min_value=0.0)
            session[column] = value
        submitted = st.form_submit_button("Score session", disabled=not ready)

    if not submitted or not ready:
        return

    try:
        probability = predict_purchase(load_pipeline(purchase_path), session)
        segment = assign_segment(load_pipeline(segment_path), session)
    except (OSError, pickle.UnpicklingError, EOFError, ImportError, AttributeError, TypeError, ValueError):
        LOGGER.exception("Session scoring failed")
        st.error("The session could not be scored. Check the input values and fitted pipelines.")
        return

    st.metric("Purchase probability", f"{probability:.1%}")
    st.metric("Visitor segment ID", str(segment))


if __name__ == "__main__":
    main()
