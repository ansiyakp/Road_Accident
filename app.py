import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# --------------------------
# PAGE SETTINGS
# --------------------------


st.set_page_config(page_title="Road Accident Severity Prediction", layout="wide")
st.title("🚗 Road Accident Severity Prediction")

# --------------------------
# LOAD MODEL
# --------------------------
try:
    with open("knn.sav", "rb") as f:
        model = pickle.load(f)
except:
    st.error("Cannot load knn.sav. Place it in the same folder.")
    st.stop()

# --------------------------
# LOAD DATA
# --------------------------
try:
    df = pd.read_csv("road_accident.csv")
except:
    st.error("Cannot load road_accident.csv")
    st.stop()

# --------------------------
# IDENTIFY CATEGORICAL COLUMNS (from your dataset)
# --------------------------
cat_cols = ["Time", "Weather", "Road_Type", "Traffic_Density", "Road_Condition"]

encoders = {}

# Fit label encoders on dataset categories (exactly matching notebook)
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Split X and Y exactly like notebook
x = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.30, random_state=0)

# Fit scaler like notebook
scaler = StandardScaler()
scaler.fit(x_train)

# --------------------------
# UI — dynamically use categories from CSV
# --------------------------
col1, col2 = st.columns(2)

with col1:
    time_inp = st.selectbox("Time", sorted(encoders["Time"].classes_), key="t")
    weather_inp = st.selectbox("Weather", sorted(encoders["Weather"].classes_), key="w")
    road_type_inp = st.selectbox("Road Type", sorted(encoders["Road_Type"].classes_), key="rt")
    traffic_inp = st.selectbox("Traffic Density", sorted(encoders["Traffic_Density"].classes_), key="td")

with col2:
    speed_inp = st.number_input("Speed (km/h)", 0, 200, 40, key="s")
    road_cond_inp = st.selectbox("Road Condition", sorted(encoders["Road_Condition"].classes_), key="rc")
    visibility_inp = st.number_input("Visibility (m)", 0, 5000, 273, key="v")

# --------------------------
# Preprocessing for prediction
# --------------------------
def preprocess(time, weather, road, traffic, speed, cond, vis):
    t = encoders["Time"].transform([time])[0]
    w = encoders["Weather"].transform([weather])[0]
    r = encoders["Road_Type"].transform([road])[0]
    td = encoders["Traffic_Density"].transform([traffic])[0]
    rc = encoders["Road_Condition"].transform([cond])[0]

    raw = np.array([[t, w, r, td, speed, rc, vis]], dtype=float)
    return scaler.transform(raw)

# --------------------------
# Prediction
# --------------------------
if st.button("👉 Predict Accident Level"):
    Xnew = preprocess(time_inp, weather_inp, road_type_inp, traffic_inp, speed_inp, road_cond_inp, visibility_inp)
    pred = model.predict(Xnew)[0]  # model returns labels like "Low" / "Medium" / "High"

    st.subheader("📌 Prediction Result")
    if pred.lower() == "low":
        st.success("🟢 Low Accident Risk")
    elif pred.lower() == "medium":
        st.warning("🟡 Medium Accident Risk")
    elif pred.lower() == "high":
        st.error("🔴 High Accident Risk")
    else:
        st.info(pred)
