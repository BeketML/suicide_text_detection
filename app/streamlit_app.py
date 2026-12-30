"""Streamlit front end. It sends the text to the API, so start `uvicorn src.api:app` first."""

import os

import requests
import streamlit as st

API_URL = os.getenv("SUICIDE_API_URL", "http://localhost:8000/predict")
MAX_TEXT_LENGTH = 10_000  # the same limit as in src/api.py

st.set_page_config(page_title="Suicidal Ideation Text Classifier", layout="centered")

st.title("Suicidal Ideation Text Classifier")
st.warning(
    "**Research demo. This is not a medical or crisis tool.** The result can be wrong and says nothing about the "
    "safety of a person. If you or someone else may be in danger, contact your local emergency services. "
    "Free support lines by country: [findahelpline.com](https://findahelpline.com)."
)
st.write("Enter a text in Russian or English. The model predicts whether it looks like posts about suicidal thoughts.")

text = st.text_area("Input text", height=200, max_chars=MAX_TEXT_LENGTH, placeholder="Type or paste a text")

if st.button("Run prediction"):
    if not text.strip():
        st.warning("Enter a text first.")
        st.stop()

    try:
        with st.spinner("Running the model"):
            response = requests.post(API_URL, json={"text": text}, timeout=60)
    except requests.RequestException:
        st.error(f"The API does not answer at {API_URL}. Start it with `uvicorn src.api:app`.")
        st.stop()

    if response.status_code == 422:
        st.warning("The text cannot be classified. It must contain words, not only links, mentions or numbers.")
    elif not response.ok:
        st.error(f"The API returned status {response.status_code}.")
    else:
        result = response.json()
        st.subheader("Prediction")
        st.write(f"**Predicted label:** {result['label']}")
        st.write(f"**Model score:** {result['confidence']:.4f}")
        st.caption("The score is not calibrated. It is not the probability that a person is at risk.")
