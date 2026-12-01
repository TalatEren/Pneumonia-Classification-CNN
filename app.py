
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="Pneumonia Classification CNN",
    page_icon="🫁",
    layout="wide"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        Path(__file__).parent / "pneumonia_model.keras",
        compile=False
    )

model = load_model()

st.title("🫁 Pneumonia Classification CNN")

st.subheader(
    "Customized CNN-Based Pneumonia Classification"
)

st.write("Developed by Talat Daylan")

st.info(
    "For academic and research purposes only. "
    "Not a medical diagnostic tool. "
    "Only upload anonymized images."
)

st.metric("Independent Test Accuracy", "81.67%")

if "upload_key" not in st.session_state:
    st.session_state.upload_key = 0

def reset():
    st.session_state.upload_key += 1

col1, col2 = st.columns(2)

with col1:

    uploaded = st.file_uploader(
        "Upload Chest X-ray",
        type=["jpg", "jpeg", "png"],
        key=f"upload_{st.session_state.upload_key}"
    )

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Chest X-ray")

    classify = st.button(
        "Classify Image",
        type="primary"
    )

    st.button(
        "Reset / Clear",
        on_click=reset
    )

with col2:

    st.subheader("Prediction Results")

    if classify and uploaded is not None:

        x = tf.convert_to_tensor(
            np.array(image),
            dtype=tf.float32
        )

        x = tf.image.rgb_to_grayscale(x)
        x = tf.image.resize(x, [128, 128])
        x = tf.expand_dims(x, axis=0)

        probability = float(
            model(x, training=False).numpy()[0][0]
        )

        category = (
            "PNEUMONIA" if probability >= 0.5
            else "NORMAL"
        )

        st.metric("Predicted Category", category)

        st.write(f"Pneumonia: {probability:.2%}")
        st.progress(probability)

        st.write(f"Normal: {1-probability:.2%}")
        st.progress(1-probability)

    elif classify:

        st.warning("Please upload an image first.")

    else:

        st.write("Upload an image to begin.")

st.divider()

st.subheader("Model Performance")

a, b, c, d, e = st.columns(5)

a.metric("Accuracy", "81.67%")
b.metric("Precision", "78.79%")
c.metric("Recall", "86.67%")
d.metric("Specificity", "76.67%")
e.metric("F1-score", "82.54%")

st.write("Dataset: 400 chest X-ray images")
st.write("Architecture: Customized CNN")
st.write("Training epochs: 10")
st.write("Parameters: 355,073")

st.subheader("Training Performance")

base = Path(__file__).parent

st.image(str(base / "training_curves.png"))

st.subheader("Confusion Matrix")

st.image(str(base / "confusion_matrix.png"))

st.subheader("Model Optimization Comparison")

st.image(str(base / "model_comparison.png"))

st.caption(
    "Model outputs are experimental classification "
    "scores and must not be used for clinical decisions."
)
