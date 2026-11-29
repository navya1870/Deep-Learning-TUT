import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from tensorflow import keras

# Load Model

@st.cache_resource
def load_model():
    return keras.models.load_model("ANN.h5")

model = load_model()

# Page Config

st.set_page_config(
    page_title="Iris Species Predictor",
    page_icon="🌸",
    layout="wide"
)

# Custom CSS

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #101827, #172554);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #60A5FA;
}

.subtitle {
    text-align: center;
    color: #CBD5E1;
    font-size: 17px;
}

div[data-testid="stMetric"] {
    background: #1E293B;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}

div.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
    border: none;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #3B82F6;
    color: white;
    border: 1px solid #60A5FA;
}

</style>
""", unsafe_allow_html=True)

# Header

st.markdown(
    '<div class="main-title">🌸 Iris Species Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Deep Learning Based Flower Classification System</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# Sidebar

st.sidebar.title("About Project")

st.sidebar.write(
    "This application uses a trained Deep Learning "
    "model to classify Iris flowers into three species."
)

st.sidebar.markdown("""
**Flower Categories:**
- Setosa
- Versicolor
- Virginica
""")

st.sidebar.info("Model: Keras Sequential Neural Network")

# Input Section

st.subheader("🌱 Enter Flower Measurements")

st.write("Adjust the measurements below to predict the flower species.")

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Sepal Measurements")

    sepal_length = st.slider(
        "Sepal Length (cm)",
        0.0, 10.0, 5.1, 0.1
    )

    sepal_width = st.slider(
        "Sepal Width (cm)",
        0.0, 10.0, 3.5, 0.1
    )

with col2:

    st.markdown("### Petal Measurements")

    petal_length = st.slider(
        "Petal Length (cm)",
        0.0, 10.0, 1.4, 0.1
    )

    petal_width = st.slider(
        "Petal Width (cm)",
        0.0, 10.0, 0.2, 0.1
    )

st.divider()

# Buttons

btn1, btn2 = st.columns(2)

with btn1:
    predict = st.button("🔍 Predict Flower")

with btn2:
    reset = st.button("🔄 Reset Inputs")

if reset:
    st.rerun()

# Prediction

if predict:

    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]], dtype=float)

    # IMPORTANT:
    # If you used a scaler during training,
    # transform input_data using that same scaler here.

    prediction = model.predict(input_data, verbose=0)

    classes = ["Setosa", "Versicolor", "Virginica"]

    predicted_index = np.argmax(prediction[0])

    predicted_flower = classes[predicted_index]

    confidence = float(prediction[0][predicted_index]) * 100

    # Results

    st.divider()

    st.subheader("🎯 Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.success(f"Predicted Flower: {predicted_flower}")

    with result_col2:

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

    # Probability Chart

    st.subheader("📊 Class-wise Prediction Probabilities")

    df = pd.DataFrame({
        "Flower": classes,
        "Probability": prediction[0] * 100
    })

    fig = px.bar(
        df,
        x="Flower",
        y="Probability",
        text_auto=".2f",
        title="Prediction Probability Distribution",
        color="Flower",
        color_discrete_sequence=[
            "#60A5FA",
            "#A78BFA",
            "#34D399"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#172554",
        plot_bgcolor="#172554",
        yaxis_range=[0, 100],
        yaxis_title="Probability (%)",
        xaxis_title="Flower Species"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Input Summary

    with st.expander("View Input Measurements"):

        st.write({
            "Sepal Length": sepal_length,
            "Sepal Width": sepal_width,
            "Petal Length": petal_length,
            "Petal Width": petal_width
        })

else:

    st.info("Enter the flower measurements and click Predict Flower to see the result.")

# Footer

st.divider()

st.markdown(
    "<center>Built with Python, Streamlit and TensorFlow | Iris Species Predictor</center>",
    unsafe_allow_html=True
)
