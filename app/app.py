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
    kind = st.radio("Property type", options["Property_Type"])
    area = st.slider("Total area (sq ft)", 200, 10000, 1000, step=50)
    bhk = st.slider("BHK", 1, 10, 2)
    baths = st.slider("Bathrooms", 1, 6, 2)
    balcony = st.toggle("Balcony", True)

row = pd.DataFrame([{
    "Total_Area": area, "BHK": bhk, "Baths": baths, "Balcony": int(balcony),
    "City": city, "Property_Type": kind, "Locality": locality,
}])
price = float(np.expm1(saved["model"].predict(row))[0])
rate = price / area
city_data = data[data["City"] == city]
city_rate = (city_data["Price_INR"] / city_data["Total_Area"]).median()

st.title("🏠 House Price Prediction System")
st.write(f"{bhk} BHK {kind.lower()} of {area:,} sq ft in {locality}, {city}")

with st.container(border=True):
    a, b, c = st.columns(3)
    a.metric("Estimated price", money(price))
    b.metric("Price per sq ft", f"₹{rate:,.0f}",
             f"{(rate / city_rate - 1) * 100:+.0f}% vs city median", delta_color="off")
    c.metric("Rough range", f"{money(price * 0.78)} to {money(price * 1.22)}")
    st.caption("Half of the test predictions were within about 22% of the listed price.")

similar_tab, emi_tab, about_tab = st.tabs(["Similar homes", "EMI calculator", "About the model"])

with similar_tab:
    same_bhk = city_data[city_data["BHK"] == bhk]
    similar = same_bhk[same_bhk["Locality"] == locality]
    if similar.empty:
        st.caption(f"No {bhk} BHK listing in {locality}, so these are from other parts of {city}.")
        similar = same_bhk
    if similar.empty:
        st.info("No listings with this BHK in this city.")
    else:
        closest = similar.loc[(similar["Total_Area"] - area).abs().sort_values().index[:5]]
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