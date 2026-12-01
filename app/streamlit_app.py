"""Streamlit frontend for the inference API. It never loads the model itself.

    uvicorn api.main:app --port 8000                 # terminal 1, repo root
    streamlit run app/streamlit_app.py               # terminal 2, repo root

BTC_API_URL points it at another API (default http://127.0.0.1:8000).
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import requests
import streamlit as st
from PIL import Image

API_URL = os.environ.get("BTC_API_URL", "http://127.0.0.1:8000").rstrip("/")
EXAMPLES = Path(__file__).parent / "examples"
LABELS = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary tumour", "no_tumor": "No tumour"}
SAMPLES = {
    "Glioma (512x512)": "glioma_512.jpg",
    "Meningioma (512x512)": "meningioma_512.jpg",
    "Pituitary tumour (512x512)": "pituitary_512.jpg",
    "No tumour": "no_tumor.jpg",
    "Meningioma, small image (a known failure)": "meningioma_small_missed.jpg",
}

st.set_page_config(page_title="Brain tumour MRI classifier", page_icon="🧠", layout="wide")


@st.cache_data(ttl=60, show_spinner=False)
def get_card() -> dict | None:
    try:
        r = requests.get(f"{API_URL}/model", timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


def call_predict(data: bytes, filename: str, explain: bool) -> tuple[dict | None, str | None]:
    try:
        r = requests.post(f"{API_URL}/predict", params={"explain": str(explain).lower()},
                          files={"file": (filename, data)}, timeout=60)
    except requests.RequestException as e:
        return None, f"Could not reach the API at {API_URL} ({type(e).__name__}). Is it running?"
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        return None, f"The API rejected the image ({r.status_code}): {detail}"
    return r.json(), None


# ---------------------------------------------------------------- sidebar: the model card
card = get_card()
with st.sidebar:
    st.header("Model")
    if card is None:
        st.error(f"API not reachable at {API_URL}. Start it with `uvicorn api.main:app --port 8000`.")
    else:
        st.markdown(f"**{card['name']}**  \n{card['architecture']}  \n{card['parameters']:,} parameters")
        v = card.get("validation")
        if v:
            st.markdown("**Validation**")
            c1, c2 = st.columns(2)
            c1.metric("Accuracy", f"{v['accuracy']:.1%}")
            c2.metric("Macro-F1", f"{v['macro_f1']:.3f}")
            st.caption(f"{v['n']} held-out images; tumour detection sensitivity {v['tumour_detection_sensitivity']:.1%}")
        for lim in card.get("known_limitations", []):
            st.warning(lim)
        if card.get("report"):
            st.caption(f"Full analysis: `{card['report']}` in the repository.")

# ---------------------------------------------------------------- main
st.title("Brain tumour MRI classifier")
st.error(card["disclaimer"] if card else
         "Research and educational prototype. Not a medical device, not clinically validated, "
         "and must not be used to diagnose, triage or treat anyone.", icon="⚠️")
st.write("Upload a single grayscale MRI slice, or try a sample. The model predicts one of four classes "
         "and can show which regions drove its answer.")

left, right = st.columns([1, 2])
with left:
    source = st.radio("Image", ["Sample", "Upload"], horizontal=True)
    data = filename = None
    if source == "Sample":
        choice = st.selectbox("Sample image", list(SAMPLES))
        filename = SAMPLES[choice]
        data = (EXAMPLES / filename).read_bytes()
    else:
        up = st.file_uploader("MRI slice (JPEG, PNG, BMP, TIFF)", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
        if up is not None:
            data, filename = up.getvalue(), up.name
    explain = st.toggle("Show Grad-CAM", value=True)
    run = st.button("Analyse", type="primary", disabled=data is None or card is None, use_container_width=True)
    if data is not None:
        st.image(Image.open(io.BytesIO(data)), caption=filename, use_container_width=True)

with right:
    if run and data is not None:
        with st.spinner("Running the model..."):
            result, error = call_predict(data, filename, explain)
        if error:
            st.error(error)
        else:
            st.session_state["result"] = result
    result = st.session_state.get("result")
    if result:
        label = LABELS.get(result["prediction"], result["prediction"])
        a, b = st.columns(2)
        a.metric("Prediction", label)
        a.caption(f"{result['confidence']:.1%} confidence")
        b.metric("Tumour probability", f"{result['tumour_probability']:.1%}",
                 help="1 minus the probability of 'no tumour'")
        for w in result["warnings"]:
            st.warning(w)
        st.markdown("**Class probabilities**")
        for cls, p in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
            st.progress(min(max(p, 0.0), 1.0), text=f"{LABELS.get(cls, cls)}: {p:.1%}")
        if result.get("gradcam"):
            gc = result["gradcam"]
            st.image(base64.b64decode(gc["png_base64"]), width=360,
                     caption=f"Grad-CAM for '{LABELS.get(gc['explained_class'], gc['explained_class'])}' "
                             f"(the {result['input']['width']}x{result['input']['height']} input as the model saw it)")
            st.caption(gc["note"])
        with st.expander("Raw API response"):
            st.json({k: v for k, v in result.items() if k != "gradcam"})
