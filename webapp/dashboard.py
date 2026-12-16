import html
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
TEAL, AMBER, MUTED = "#0F766E", "#F59E0B", "#9DBFBA"

st.set_page_config(page_title="House Price Prediction System", page_icon="🏠", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.hero {background: linear-gradient(135deg, #0F766E 0%, #115E59 55%, #134E4A 100%);
 border-radius: 20px; padding: 28px 36px; color: #fff; margin-bottom: 22px;}
.hero h1 {color: #fff; font-size: 2.2rem; margin: 0; padding: 0;}
.hero p {color: #CFE8E4; margin: 6px 0 0; font-size: 1.05rem;}
.price-card {background: #fff; border: 1px solid #D5E6E3; border-radius: 20px; padding: 26px 30px;
 box-shadow: 0 6px 24px rgba(15,118,110,.10); margin-bottom: 18px;}
.price-card .label {color: #5B7C78; font-size: .95rem; letter-spacing: .5px; text-transform: uppercase;}
.price-card .price {font-size: 3.4rem; font-weight: 700; color: #0F766E; line-height: 1.15;}
.chips span {display: inline-block; background: #E6F2F1; color: #12312E; border-radius: 999px;
 padding: 4px 14px; margin: 8px 8px 0 0; font-size: .9rem;}
.track {position: relative; height: 10px; border-radius: 999px; margin: 26px 0 10px;
 background: linear-gradient(90deg, #99D5CE, #0F766E, #99D5CE);}
.dot {position: absolute; left: 50%; top: -5px; width: 20px; height: 20px; border-radius: 50%;
 background: #F59E0B; border: 3px solid #fff; transform: translateX(-50%); box-shadow: 0 2px 6px rgba(0,0,0,.25);}
.ends {display: flex; justify-content: space-between; color: #5B7C78; font-size: .9rem;}
.ends b {color: #12312E; font-size: 1.05rem;}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #D5E6E3; border-radius: 16px;
 padding: 14px 18px; box-shadow: 0 2px 10px rgba(15,118,110,.06);}
.homes {display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 16px;}
.home {background: #fff; border: 1px solid #D5E6E3; border-left: 5px solid #0F766E; border-radius: 14px;
 padding: 16px 18px; transition: transform .15s, box-shadow .15s;}
.home:hover {transform: translateY(-4px); box-shadow: 0 8px 20px rgba(15,118,110,.18);}
.home b {display: block; font-size: 1rem; color: #12312E;}
.home small {color: #5B7C78; display: block; margin-top: 4px;}
.home .p {color: #0F766E; font-size: 1.35rem; font-weight: 700; margin-top: 10px;}
.footer {text-align: center; color: #7A9692; font-size: .85rem; margin-top: 28px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "house_price_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "processed" / "cleaned_data.csv")


def money(value):
    return f"₹{value / 1e7:.2f} crore" if value >= 1e7 else f"₹{value / 1e5:.1f} lakh"


saved, data = load_model(), load_data()
model, options = saved["model"], saved["options"]

with st.sidebar:
    st.header("🔧 Property details")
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
price = float(np.expm1(model.predict(row))[0])
low, high = price * 0.78, price * 1.22
rate = price / area
city_data = data[data["City"] == city]
city_rate = (city_data["Price_INR"] / city_data["Total_Area"]).median()

st.markdown("""
<div class="hero"><h1>🏠 House Price Prediction System</h1>
<p>Adjust the details on the left and the estimate updates instantly.</p></div>
""", unsafe_allow_html=True)

per_bhk = area / bhk
if per_bhk < 250:
    st.warning("This area is very small for that many bedrooms, so the estimate may be unreliable.")
elif per_bhk > 3500:
    st.warning("This area is unusually large per bedroom, so the estimate may be unreliable.")

chips = "".join(f"<span>{c}</span>" for c in [
    f"📍 {html.escape(locality)}, {html.escape(city)}", f"🏠 {html.escape(kind)}",
    f"📐 {area:,} sq ft", f"🛏 {bhk} BHK", f"🛁 {baths} baths",
    "Balcony" if balcony else "No balcony"])
st.markdown(
    f'<div class="price-card"><div class="label">Estimated price</div>'
    f'<div class="price">{money(price)}</div><div class="chips">{chips}</div>'
    f'<div class="track"><div class="dot"></div></div>'
    f'<div class="ends"><span>Likely low<br><b>{money(low)}</b></span>'
    f'<span style="text-align:right">Likely high<br><b>{money(high)}</b></span></div></div>',
    unsafe_allow_html=True)

emi_default = (price * 0.8) * (0.085 / 12) * (1 + 0.085 / 12) ** 240 / ((1 + 0.085 / 12) ** 240 - 1)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Price per sq ft", f"₹{rate:,.0f}", f"{(rate / city_rate - 1) * 100:+.0f}% vs city median", delta_color="off")
k2.metric(f"{city} median per sq ft", f"₹{city_rate:,.0f}")
k3.metric("EMI (20% down, 20 years)", f"₹{emi_default:,.0f}")
k4.metric(f"Listings in {city}", f"{len(city_data):,}")

st.write("")
t1, t2, t3, t4 = st.tabs(["🏘️ Similar homes", "📈 Price vs area", "🌆 Compare cities", "💰 EMI calculator"])

with t1:
    same_bhk = city_data[city_data["BHK"] == bhk]
    similar = same_bhk[same_bhk["Locality"] == locality]
    if similar.empty:
        st.caption(f"No {bhk} BHK listing in {locality}, so these are from other parts of {city}.")
        similar = same_bhk
    if similar.empty:
        st.info("No listings with this BHK in this city.")
    else:
        closest = similar.loc[(similar["Total_Area"] - area).abs().sort_values().index[:6]]
        cards = "".join(
            f'<div class="home"><b>{html.escape(str(r.Name))}</b>'
            f'<small>{html.escape(str(r.Locality))} · {html.escape(str(r.Property_Type))}</small>'
            f'<small>{int(r.Total_Area):,} sq ft</small><div class="p">{html.escape(str(r.Price))}</div></div>'
            for r in closest.itertuples())
        st.markdown(f'<div class="homes">{cards}</div>', unsafe_allow_html=True)

with t2:
    areas = np.arange(200, 10001, 200)
    grid = pd.concat([row] * len(areas), ignore_index=True)
    grid["Total_Area"] = areas
    curve = pd.DataFrame({"Area (sq ft)": areas, "Price (lakh)": np.expm1(model.predict(grid)) / 1e5})
    now = pd.DataFrame({"Area (sq ft)": [area], "Price (lakh)": [price / 1e5]})
    tip = ["Area (sq ft)", alt.Tooltip("Price (lakh):Q", format=".1f")]
    line = alt.Chart(curve).mark_line(color=TEAL, strokeWidth=3).encode(x="Area (sq ft):Q", y="Price (lakh):Q", tooltip=tip)
    dot = alt.Chart(now).mark_circle(color=AMBER, size=220).encode(x="Area (sq ft):Q", y="Price (lakh):Q", tooltip=tip)
    st.altair_chart((line + dot).properties(height=380), width="stretch")
    st.caption("How the estimate changes if only the area is changed. The orange dot is your current selection.")

with t3:
    rows = []
    for c in options["City"]:
        loc = data.loc[data["City"] == c, "Locality"].mode().iat[0]
        rows.append({**row.iloc[0].to_dict(), "City": c, "Locality": loc})
    cmp = pd.DataFrame(rows)
    cmp_out = pd.DataFrame({"City": cmp["City"], "Locality used": cmp["Locality"],
                            "Price (lakh)": np.expm1(model.predict(cmp)) / 1e5})
    bars = alt.Chart(cmp_out).mark_bar(cornerRadiusEnd=6).encode(
        y=alt.Y("City:N", sort="-x", title=None),
        x=alt.X("Price (lakh):Q"),
        color=alt.condition(alt.datum.City == city, alt.value(TEAL), alt.value(MUTED)),
        tooltip=["City", "Locality used", alt.Tooltip("Price (lakh):Q", format=".1f")])
    st.altair_chart(bars.properties(height=60 + 40 * len(cmp_out)), width="stretch")
    st.caption("The same property in each city, using that city's most common locality.")

with t4:
    c1, c2, c3 = st.columns(3)
    down = c1.slider("Down payment (%)", 10, 90, 20)
    interest = c2.slider("Interest rate (% per year)", 6.0, 14.0, 8.5, 0.1)
    years = c3.slider("Loan period (years)", 5, 30, 20)
    loan = price * (1 - down / 100)
    r, n = interest / 1200, years * 12
    emi = loan * r * (1 + r) ** n / ((1 + r) ** n - 1)
    x, y, z = st.columns(3)
    x.metric("Loan amount", money(loan))
    y.metric("Monthly EMI", f"₹{emi:,.0f}")
    z.metric("Total interest", money(emi * n - loan))

st.markdown('<div class="footer">Estimates are based on listing data and are not a valuation.</div>',
            unsafe_allow_html=True)