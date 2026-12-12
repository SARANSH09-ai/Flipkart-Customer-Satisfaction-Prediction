import os
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="Flipkart CSAT Predictor", page_icon="📊", layout="wide")
st.title("Flipkart Customer Satisfaction Predictor")
st.caption("Educational ML demo — predictions are estimates, not guarantees.")

MODEL_PATH = "artifacts/csat_model.joblib"
DATA_PATH = "data/Customer_support_data.csv"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_options():
    df = pd.read_csv(DATA_PATH)
    return df

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Run all cells in Flipkart_CSAT_Classification.ipynb first.")
    st.stop()
if not os.path.exists(DATA_PATH):
    st.error("Dataset not found at data/Customer_support_data.csv.")
    st.stop()

model = load_model()
df = load_options()

st.subheader("Enter support interaction details")
left, right = st.columns(2)

def options(col):
    vals = df[col].dropna().astype(str).value_counts().index.tolist()
    return vals if vals else ["Unknown"]

with left:
    channel = st.selectbox("Channel", options("channel_name"))
    subcat = st.selectbox("Issue sub-category", options("Sub-category"))
    tenure = st.selectbox("Agent tenure", options("Tenure Bucket"))
    shift = st.selectbox("Agent shift", options("Agent Shift"))
with right:
    city = st.selectbox("Customer city", options("Customer_City"))
    product = st.selectbox("Product category", options("Product_category"))
    price = st.number_input("Item price", min_value=0.0, value=1000.0, step=100.0)
    response = st.number_input("Response time (minutes)", min_value=0.0, value=15.0, step=1.0)
    hour = st.slider("Hour issue was reported", 0, 23, 12)
    weekday = st.slider("Weekday (Monday=0)", 0, 6, 2)

# Model feature schema is reproduced from the notebook.
row = pd.DataFrame([{
    "channel_name": channel,
    "Sub-category": subcat,
    "Customer_City": city,
    "Product_category": product,
    "Item_price": price,
    "connected_handling_time": None,
    "Tenure Bucket": tenure,
    "Agent Shift": shift,
    "response_minutes": response,
    "reported_hour": hour,
    "reported_weekday": weekday,
    "log_item_price": __import__("math").log1p(price)
}])

# Add any columns expected by the fitted preprocessor; absent optional fields are missing.
expected = model.named_steps["preprocess"].feature_names_in_
for col in expected:
    if col not in row.columns:
        row[col] = None
row = row[list(expected)]

if st.button("Predict satisfaction", type="primary"):
    probability = float(model.predict_proba(row)[0, 1])
    label = "Potentially dissatisfied" if probability >= 0.5 else "Likely satisfied"
    st.metric("Model estimate", label)
    st.metric("Estimated dissatisfaction probability", f"{probability:.1%}")
    st.info("Use this estimate as a prompt for supportive follow-up, not as a definitive judgment.")
