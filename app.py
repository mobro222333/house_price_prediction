import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from xgboost import XGBRegressor

HERE = Path(__file__).parent
STREET_SVG = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 360" preserveAspectRatio="xMidYMax slice"><path d="M0 300Q300 210 600 280T1200 260V360H0Z" fill="#A9D3B4"/><rect x="35" y="275.6" width="10" height="54.400000000000006" fill="#7A5137"/><circle cx="40" cy="262" r="34" fill="#3F8A5C"/><rect x="212.39999999999998" y="162" width="16" height="46" fill="#8E3426"/><rect x="90" y="210" width="170" height="120" fill="#E8B04B"/><path d="M76 212 L175.0 148 L274 212 Z" fill="#8E3426"/><rect x="113.8" y="232" width="34.0" height="34" fill="#FFD97A" stroke="#fff" stroke-width="4"/><path d="M130.8 232v34M113.8 249h34.0" stroke="#fff" stroke-width="3"/><rect x="202.2" y="232" width="34.0" height="34" fill="#FFD97A" stroke="#fff" stroke-width="4"/><path d="M219.2 232v34M202.2 249h34.0" stroke="#fff" stroke-width="3"/><rect x="159.7" y="278" width="30.599999999999998" height="52" fill="#1F2A44"/><circle cx="183.5" cy="304" r="3" fill="#FFD97A"/><rect x="300" y="288.4" width="10" height="41.6" fill="#7A5137"/><circle cx="305" cy="278" r="26" fill="#3F8A5C"/><rect x="460.8" y="187" width="16" height="46" fill="#35507A"/><rect x="360" y="235" width="140" height="95" fill="#F4F6F8"/><path d="M346 237 L430.0 173 L514 237 Z" fill="#35507A"/><rect x="379.6" y="257" width="28.0" height="34" fill="#FFD97A" stroke="#fff" stroke-width="4"/><path d="M393.6 257v34M379.6 274h28.0" stroke="#fff" stroke-width="3"/><rect x="452.4" y="257" width="28.0" height="34" fill="#FFD97A" stroke="#fff" stroke-width="4"/><path d="M466.4 257v34M452.4 274h28.0" stroke="#fff" stroke-width="3"/><rect x="417.4" y="278" width="25.2" height="52" fill="#1F2A44"/><circle cx="437.0" cy="304" r="3" fill="#FFD97A"/><path d="M515 330v-26l6-8 6 8v26z" fill="#fff"/><path d="M535 330v-26l6-8 6 8v26z" fill="#fff"/><path d="M555 330v-26l6-8 6 8v26z" fill="#fff"/><path d="M575 330v-26l6-8 6 8v26z" fill="#fff"/><path d="M595 330v-26l6-8 6 8v26z" fill="#fff"/><rect x="515" y="312" width="85" height="5" fill="#fff"/><rect x="635" y="266.0" width="10" height="64.0" fill="#7A5137"/><circle cx="640" cy="250" r="40" fill="#3F8A5C"/><rect x="851.2" y="142" width="16" height="46" fill="#1F2A44"/><rect x="700" y="190" width="210" height="140" fill="#B5432F"/><path d="M686 192 L805.0 128 L924 192 Z" fill="#1F2A44"/><rect x="729.4" y="212" width="42.0" height="34" fill="#FFD97A" stroke="#fff" stroke-width="4"/><path d="M750.4 212v34M729.4 229h42.0" stroke="#fff" stroke-width="3"/><rect x="838.6" y="212" width="42.0" height="34" fill="#FFD97A" stroke="#fff" stroke-width="4"/><path d="M859.6 212v34M838.6 229h42.0" stroke="#fff" stroke-width="3"/><rect x="786.1" y="278" width="37.8" height="52" fill="#1F2A44"/><circle cx="815.5" cy="304" r="3" fill="#FFD97A"/><rect x="1170" y="272.4" width="10" height="57.6" fill="#7A5137"/><circle cx="1175" cy="258" r="36" fill="#3F8A5C"/><rect x="1129.2" y="192" width="16" height="46" fill="#8E3426"/><rect x="1050" y="240" width="110" height="90" fill="#7FA9C9"/><path d="M1036 242 L1105.0 178 L1174 242 Z" fill="#8E3426"/><rect x="1065.4" y="262" width="22.0" height="34" fill="#FFD97A" stroke="#fff" stroke-width="4"/><path d="M1076.4 262v34M1065.4 279h22.0" stroke="#fff" stroke-width="3"/><rect x="1122.6" y="262" width="22.0" height="34" fill="#FFD97A" stroke="#fff" stroke-width="4"/><path d="M1133.6 262v34M1122.6 279h22.0" stroke="#fff" stroke-width="3"/><rect x="1095.1" y="278" width="19.8" height="52" fill="#1F2A44"/><circle cx="1110.5" cy="304" r="3" fill="#FFD97A"/><rect x="940" y="270" width="7" height="60" fill="#7A5137"/><rect x="905" y="240" width="78" height="38" rx="3" fill="#fff" stroke="#B5432F" stroke-width="4"/><text x="944" y="266" font-family="Arial" font-size="20" font-weight="bold" text-anchor="middle" fill="#B5432F">SOLD</text><circle cx="590" cy="262" r="12" fill="#C98F65"/><path d="M576 312v-24q14-18 28 0v24z" fill="#35507A"/><path d="M583 310v22M597 310v22" stroke="#1F2A44" stroke-width="7"/><circle cx="1000" cy="262" r="12" fill="#C98F65"/><path d="M986 312v-24q14-18 28 0v24z" fill="#B5432F"/><path d="M993 310v22M1007 310v22" stroke="#1F2A44" stroke-width="7"/><path d="M1010 288l24-18" stroke="#B5432F" stroke-width="7" stroke-linecap="round"/><circle cx="1040" cy="264" r="7" fill="none" stroke="#C9921A" stroke-width="4"/><path d="M1046 264h20v8M1058 264v7" stroke="#C9921A" stroke-width="4" fill="none"/><rect y="330" width="1200" height="30" fill="#4F9A68"/></svg>'''
st.set_page_config(page_title="Ames Home Price Estimator", page_icon="🏡", layout="wide")


@st.cache_resource
def load_model():
    model = XGBRegressor()
    model.load_model(HERE / "model.json")
    meta = json.loads((HERE / "model_metadata.json").read_text())
    return model, meta


@st.cache_data
def load_data():
    df = pd.read_csv(HERE / "house_ready.csv")
    df["Neighborhood_Name"] = df["Neighborhood_Name"].fillna("Unknown")
    return df


model, meta = load_model()
df = load_data()
D, OPT, RNG = meta["defaults"], meta["options"], meta["ranges"]

art = base64.b64encode(STREET_SVG.encode()).decode()
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@700;800&display=swap');
.stApp {{
  background: #CFE6F5 url("data:image/svg+xml;base64,{art}") bottom center / max(100%, 900px) auto no-repeat fixed;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{
  max-width: 1050px; background: rgba(255,255,255,.96); border-radius: 18px 18px 4px 4px;
  padding: 2.5rem; margin-top: 2rem; margin-bottom: 34vh;
}}
.hero {{ width:100%; border-radius:12px; background:#CFE6F5; display:block; }}
h1, h2, h3 {{ font-family: 'Bricolage Grotesque', sans-serif; }}
.price {{ background:#1F2A44; color:#fff; border-radius:12px; padding:1.4rem; text-align:center;
         border-bottom: 8px solid #B5432F; margin-bottom:1rem; }}
.price b {{ display:block; font: 800 3rem 'Bricolage Grotesque', sans-serif; color:#FFD97A; }}
</style>
""", unsafe_allow_html=True)

DWELLING = {20: "1-story, 1946 and newer", 30: "1-story, 1945 and older", 40: "1-story with finished attic",
            45: "1½-story, unfinished", 50: "1½-story, finished", 60: "2-story, 1946 and newer",
            70: "2-story, 1945 and older", 75: "2½-story", 80: "Split or multi-level", 85: "Split foyer",
            90: "Duplex", 120: "1-story townhouse (planned development)", 150: "1½-story townhouse (planned development)",
            160: "2-story townhouse (planned development)", 180: "Multi-level townhouse (planned development)",
            190: "2-family conversion"}
GRADES = {"Ex": "Excellent", "Gd": "Good", "TA": "Typical", "Fa": "Fair", "Po": "Poor", "None": "None"}


def num(col, label, help=None):
    lo, hi = RNG[col]
    return st.number_input(label, lo, hi, D[col], key=col, help=help)


def pick(col, label, fmt=str):
    return st.selectbox(label, OPT[col], index=OPT[col].index(D[col]), key=col, format_func=fmt)


def grade(value):
    return GRADES.get(value, value)


def reset():
    for col in meta["features"]:
        st.session_state.pop(col, None)


st.markdown(f'<img class="hero" alt="A street of houses with a new owner holding a key" '
            f'src="data:image/svg+xml;base64,{art}">', unsafe_allow_html=True)
st.title("Find out what a house is worth")
st.write("Change only what you know. Every field already holds a typical Ames home, "
         "so you can leave the rest as it is.")

estimate_tab, insight_tab = st.tabs(["🔑 Estimate a price", "📊 Market insights"])

with estimate_tab:
    result = st.container()
    v = {}
    with st.expander("Location and lot", expanded=True):
        a, b, c = st.columns(3)
        with a:
            v["Neighborhood_Name"] = pick("Neighborhood_Name", "Neighborhood")
            v["Zoning_Classification"] = pick("Zoning_Classification", "Zoning")
        with b:
            v["Lot_Area_SqFt"] = num("Lot_Area_SqFt", "Lot area (sq ft)")
            v["Lot_Frontage_Feet"] = num("Lot_Frontage_Feet", "Street frontage (ft)")
        with c:
            v["Proximity_Condition"] = pick("Proximity_Condition", "Nearby roads or railway",
                                            lambda s: {"Norm": "Normal", "Feedr": "Feeder street", "Artery": "Main road",
                                                       "PosN": "Near a park or green space", "PosA": "Next to a park or green space",
                                                       "RRAn": "Next to north-south railway", "RRAe": "Next to east-west railway",
                                                       "RRNn": "Near north-south railway", "RRNe": "Near east-west railway"}.get(s, s))
            v["Driveway_Is_Paved"] = pick("Driveway_Is_Paved", "Driveway")

    with st.expander("Size and rooms", expanded=True):
        a, b, c = st.columns(3)
        with a:
            v["First_Floor_SqFt"] = num("First_Floor_SqFt", "Ground floor (sq ft)")
            v["Second_Floor_SqFt"] = num("Second_Floor_SqFt", "Second floor (sq ft)", "0 if there is none")
            v["Low_Quality_Finished_SqFt"] = num("Low_Quality_Finished_SqFt", "Low-quality finished area (sq ft)")
            v["Above_Grade_Living_SqFt"] = (v["First_Floor_SqFt"] + v["Second_Floor_SqFt"]
                                            + v["Low_Quality_Finished_SqFt"])
            st.metric("Total living area (added up for you)", f'{v["Above_Grade_Living_SqFt"]:,} sq ft')
        with b:
            v["Bedrooms_Above_Grade"] = num("Bedrooms_Above_Grade", "Bedrooms")
            v["Full_Bathrooms"] = num("Full_Bathrooms", "Full bathrooms")
            v["Half_Bathrooms"] = num("Half_Bathrooms", "Half bathrooms")
        with c:
            v["Kitchens_Above_Grade"] = num("Kitchens_Above_Grade", "Kitchens")
            v["Total_Rooms_Above_Grade"] = num("Total_Rooms_Above_Grade", "Total rooms (not counting bathrooms)")
            v["Fireplace_Count"] = num("Fireplace_Count", "Fireplaces")

    with st.expander("Age and quality"):
        a, b, c = st.columns(3)
        with a:
            v["Dwelling_Type"] = pick("Dwelling_Type", "House type", lambda k: DWELLING.get(k, k))
            v["Construction_Year"] = num("Construction_Year", "Year built")
            v["Remodel_Year"] = num("Remodel_Year", "Year last remodeled", "Same as year built if never remodeled")
            v["Foundation_Type"] = pick("Foundation_Type", "Foundation")
        with b:
            v["Overall_Quality_Score"] = num("Overall_Quality_Score", "Overall quality (1 to 10)")
            v["Overall_Condition_Score"] = num("Overall_Condition_Score", "Overall condition (1 to 10)")
            v["Kitchen_Quality"] = pick("Kitchen_Quality", "Kitchen quality", grade)
        with c:
            v["Exterior_Quality"] = pick("Exterior_Quality", "Exterior quality", grade)
            v["Exterior_Condition"] = pick("Exterior_Condition", "Exterior condition", grade)
            v["Fireplace_Quality"] = pick("Fireplace_Quality", "Fireplace quality", grade)

    with st.expander("Extras"):
        a, b, c = st.columns(3)
        with a:
            v["Fence_Quality"] = pick("Fence_Quality", "Fence")
        with b:
            v["Miscellaneous_Feature"] = pick("Miscellaneous_Feature", "Other feature")
        with c:
            v["Miscellaneous_Value"] = num("Miscellaneous_Value", "Value of that feature ($)")

    st.button("Reset to typical values", on_click=reset)

    # Keep impossible combinations away from the model
    if v["Remodel_Year"] < v["Construction_Year"]:
        v["Remodel_Year"] = v["Construction_Year"]
    if v["Fireplace_Count"] == 0:
        v["Fireplace_Quality"] = "None"

    row = pd.get_dummies(pd.DataFrame([v])[meta["features"]], columns=meta["one_hot_columns"], dtype=int)
    # get_dummies sees one value per column here, so align to the training columns
    row = row.reindex(columns=meta["model_columns"], fill_value=0)
    price = float(np.exp(model.predict(row)[0]))

    with result:
        typical_error = meta["metrics"]["test_median_pct_error"]
        st.markdown(f'<div class="price">Estimated sale price<b>${price:,.0f}</b>'
                    f'Half of test estimates were within {typical_error}% of the real price</div>',
                    unsafe_allow_html=True)
        peers = df[df["Neighborhood_Name"] == v["Neighborhood_Name"]]["Sale_Price_Dollars"]
        if len(peers):
            st.caption(f'{v["Neighborhood_Name"]}: typical (median) sale ${peers.median():,.0f} '
                       f'from {len(peers)} homes. Your estimate is above {np.mean(peers < price):.0%} of them.')

with insight_tab:
    P = "Sale_Price_Dollars"
    a, b, c = st.columns(3)
    a.metric("Homes in the data", f"{len(df):,}")
    b.metric("Median sale price", f"${df[P].median():,.0f}")
    c.metric("Median living area", f"{df.Above_Grade_Living_SqFt.median():,.0f} sq ft")

    def show(fig):
        fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), paper_bgcolor="white", plot_bgcolor="white")
        st.plotly_chart(fig)

    show(px.histogram(df, x=P, nbins=60, title="What homes sold for",
                      labels={P: "Sale price ($)"}, color_discrete_sequence=["#35507A"]))
    st.write(f"Half of all homes sold between ${df[P].quantile(.25):,.0f} and ${df[P].quantile(.75):,.0f}.")

    hood = (df[df.Neighborhood_Name != "Unknown"].groupby("Neighborhood_Name")[P]
            .agg(["median", "count"]).query("count >= 20").sort_values("median"))
    show(px.bar(hood, x="median", y=hood.index, orientation="h", title="Median price by neighborhood (20+ sales)",
                labels={"median": "Median price ($)", "y": ""}, height=600, color_discrete_sequence=["#B5432F"]))
    st.write(f"The median in {hood.index[-1]} is {hood['median'].iloc[-1] / hood['median'].iloc[0]:.1f} times "
             f"the median in {hood.index[0]}.")

    show(px.scatter(df, x="Above_Grade_Living_SqFt", y=P, color="Overall_Quality_Score", opacity=.6,
                    title="Bigger and better-built homes sell for more", color_continuous_scale="Viridis",
                    labels={P: "Sale price ($)", "Above_Grade_Living_SqFt": "Living area (sq ft)",
                            "Overall_Quality_Score": "Quality"}))

    decade = df.groupby(df.Construction_Year // 10 * 10)[P].median()
    show(px.line(x=decade.index, y=decade.values, markers=True, title="Median price by decade built",
                 labels={"x": "Decade built", "y": "Median price ($)"}))

    fp = df.groupby(df.Fireplace_Count > 0)[P].median()
    st.write(f"Homes with a fireplace have a median price of ${fp[True]:,.0f}, against ${fp[False]:,.0f} without. "
             "They also tend to be bigger, so the fireplace is not the whole reason.")
    st.caption("Ames, Iowa sales from 2006 to 2010. Estimates reflect that market, not today's prices.")
