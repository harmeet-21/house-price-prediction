from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="House Price Prediction System", page_icon="🏠", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "house_price_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "processed" / "cleaned_data.csv")


def money(value):
    return f"₹{value / 1e7:.2f} crore" if value >= 1e7 else f"₹{value / 1e5:.1f} lakh"


saved, data = load_model(), load_data()
options = saved["options"]

with st.sidebar:
    st.header("Property details")
    city = st.selectbox("City", options["City"])
    locality = st.selectbox("Locality", options["Locality"][city])

    with st.form("property_form"):
        kind = st.radio("Property type", options["Property_Type"])
        area = st.slider("Total area (sq ft)", 200, 10000, 1000, step=50)
        bhk = st.slider("BHK", 1, 10, 2)
        baths = st.slider("Bathrooms", 1, 6, 2)
        balcony = st.toggle("Balcony", True)
        submitted = st.form_submit_button("Predict price", type="primary", width="stretch")

if submitted:
    st.session_state["inputs"] = {
        "city": city, "locality": locality, "kind": kind,
        "area": area, "bhk": bhk, "baths": baths, "balcony": balcony,
    }

st.title("🏠 House Price Prediction System")

if "inputs" not in st.session_state:
    st.info("Choose the property details in the sidebar, then click **Predict price**.")
    st.stop()

p = st.session_state["inputs"]
row = pd.DataFrame([{
    "Total_Area": p["area"], "BHK": p["bhk"], "Baths": p["baths"], "Balcony": int(p["balcony"]),
    "City": p["city"], "Property_Type": p["kind"], "Locality": p["locality"],
}])
price = float(np.expm1(saved["model"].predict(row))[0])
rate = price / p["area"]
city_data = data[data["City"] == p["city"]]
city_rate = (city_data["Price_INR"] / city_data["Total_Area"]).median()

st.write(f"{p['bhk']} BHK {p['kind'].lower()} of {p['area']:,} sq ft in {p['locality']}, {p['city']}")

with st.container(border=True):
    a, b, c, d = st.columns(4)
    a.metric("Estimated price", money(price))
    b.metric("Price per sq ft", f"₹{rate:,.0f}",
             f"{(rate / city_rate - 1) * 100:+.0f}% vs city median", delta_color="off")
    c.metric("Likely low", money(price * 0.78))
    d.metric("Likely high", money(price * 1.22))
    st.caption("Half of the test predictions were within about 22% of the listed price.")

similar_tab, emi_tab, about_tab = st.tabs(["Similar homes", "EMI calculator", "About the model"])

with similar_tab:
    same_bhk = city_data[city_data["BHK"] == p["bhk"]]
    similar = same_bhk[same_bhk["Locality"] == p["locality"]]
    if similar.empty:
        st.caption(f"No {p['bhk']} BHK listing in {p['locality']}, so these are from other parts of {p['city']}.")
        similar = same_bhk
    if similar.empty:
        st.info("No listings with this BHK in this city.")
    else:
        closest = similar.loc[(similar["Total_Area"] - p["area"]).abs().sort_values().index[:5]]
        st.dataframe(closest[["Name", "Locality", "Property_Type", "Total_Area", "Price"]],
                     hide_index=True)

with emi_tab:
    down = st.slider("Down payment (%)", 10, 90, 20)
    interest = st.slider("Interest rate (% per year)", 6.0, 14.0, 8.5, 0.1)
    years = st.slider("Loan period (years)", 5, 30, 20)
    loan = price * (1 - down / 100)
    r, n = interest / 1200, years * 12
    emi = loan * r * (1 + r) ** n / ((1 + r) ** n - 1)
    x, y, z = st.columns(3)
    x.metric("Loan amount", money(loan))
    y.metric("Monthly EMI", f"₹{emi:,.0f}")
    z.metric("Total interest", money(emi * n - loan))

with about_tab:
    st.write(f"Trained on {len(data):,} cleaned listings.")
    st.table(pd.DataFrame({
        "Model": ["Ridge", "Random Forest", "Gradient Boosting"],
        "Cross-validation R²": [0.650, 0.732, 0.740],
    }))
    st.write("Limitations: asking prices only, with no property age or amenities.")