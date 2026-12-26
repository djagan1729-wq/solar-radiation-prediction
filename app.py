
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Solar Power Prediction",
    page_icon="☀️",
    layout="wide"
)

# LOAD MODEL
@st.cache_resource
def load_model():
    return joblib.load("model/solar_model.pkl")

bundle = load_model()

model = bundle["model"]
ranges = bundle["ranges"]
defaults = bundle["defaults"]
metrics = bundle["metrics"]

# HEADER
st.title("☀️ Solar Power Prediction Dashboard")

st.write(
    "Predict solar radiation using Machine Learning "
    "and weather conditions."
)

st.divider()

# SIDEBAR INPUTS
st.sidebar.header("🌤️ Weather Parameters")
st.sidebar.write("Enter the weather conditions:")

with st.sidebar.form("weather_form"):

    temperature = st.slider(
        "Temperature (°F)",
        float(ranges["Temperature"][0]),
        float(ranges["Temperature"][1]),
        float(defaults["Temperature"])
    )

    pressure = st.slider(
        "Atmospheric Pressure (inHg)",
        float(ranges["Pressure"][0]),
        float(ranges["Pressure"][1]),
        float(defaults["Pressure"])
    )

    humidity = st.slider(
        "Humidity (%)",
        float(ranges["Humidity"][0]),
        float(ranges["Humidity"][1]),
        float(defaults["Humidity"])
    )

    wind_direction = st.slider(
        "Wind Direction (°)",
        float(ranges["WindDirection(Degrees)"][0]),
        float(ranges["WindDirection(Degrees)"][1]),
        float(defaults["WindDirection(Degrees)"])
    )

    speed = st.slider(
        "Wind Speed (mph)",
        float(ranges["Speed"][0]),
        float(ranges["Speed"][1]),
        float(defaults["Speed"])
    )

    predict_button = st.form_submit_button(
        "☀️ Predict Solar Radiation",
        type="primary"
    )

# WEATHER INPUT DATA
input_data = pd.DataFrame([{
    "Temperature": temperature,
    "Pressure": pressure,
    "Humidity": humidity,
    "WindDirection(Degrees)": wind_direction,
    "Speed": speed
}])

# WEATHER SUMMARY
st.subheader("Weather Conditions")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Temperature", f"{temperature:.1f} °F")
c2.metric("Pressure", f"{pressure:.2f} inHg")
c3.metric("Humidity", f"{humidity:.1f}%")
c4.metric("Wind Direction", f"{wind_direction:.1f}°")
c5.metric("Wind Speed", f"{speed:.2f} mph")

st.divider()

# PREDICTION
st.subheader("Solar Radiation Prediction")

if predict_button:

    prediction = model.predict(input_data)[0]

    st.success("Prediction generated successfully!")

    st.metric(
        label="Predicted Solar Radiation",
        value=f"{prediction:.2f} W/m²"
    )

    # GRAPH
    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(
        ["Predicted Radiation"],
        [prediction]
    )

    ax.set_ylabel("Solar Radiation (W/m²)")
    ax.set_title("Predicted Solar Radiation")

    st.pyplot(fig)

else:
    st.info(
        "Adjust the weather parameters in the sidebar "
        "and click Predict Solar Radiation."
    )

st.divider()

# MODEL PERFORMANCE
st.subheader("Machine Learning Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{metrics['MAE']:.2f}")
col2.metric("RMSE", f"{metrics['RMSE']:.2f}")
col3.metric("R² Score", f"{metrics['R2']:.4f}")

st.caption(
    "Algorithm: Random Forest Regression | "
    "Dataset: Historical solar radiation observations"
)

st.divider()

# ABOUT PROJECT
st.subheader("About This Project")

st.write("""
This project uses a Random Forest Regression model
to estimate solar radiation based on weather parameters.

Input features:
- Temperature
- Atmospheric Pressure
- Humidity
- Wind Direction
- Wind Speed

The model was trained using historical weather data.
Its predictions are estimates, not real-time solar
measurements or guaranteed future forecasts.
""")

st.info(
    "Note: Model performance is based on a chronological "
    "test split of the historical dataset."
)
