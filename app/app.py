import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Zomato Market Intelligence",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom Zomato-Inspired Theme & UI Styling ─────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Hero Header */
.hero-banner {
    background: linear-gradient(135deg, #E23744 0%, #CB202D 60%, #9E141E 100%);
    color: white;
    padding: 1.8rem 2.2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 24px rgba(226, 55, 68, 0.22);
}
.hero-banner h1 {
    margin: 0;
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.hero-banner p {
    margin: 0.4rem 0 0 0;
    font-size: 1rem;
    opacity: 0.92;
}

/* Metric Cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #F0E6E7;
    border-top: 4px solid #E23744;
    border-radius: 12px;
    padding: 1.2rem 1rem;
    text-align: center;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.03);
    transition: transform 0.15s ease;
}
.metric-card:hover {
    transform: translateY(-2px);
}
.metric-card .label {
    font-size: 11px;
    font-weight: 600;
    color: #888;
    text-transform: uppercase;
    letter-spacing: .07em;
    margin-bottom: 4px;
}
.metric-card .value {
    font-size: 28px;
    font-weight: 700;
    color: #1C1C1C;
}
.metric-card .sub {
    font-size: 12px;
    color: #999;
    margin-top: 3px;
}

/* Info Cards */
.info-card {
    background: #FFF9F9;
    border: 1px solid #FADBD8;
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    height: 100%;
}
.info-card h4 {
    color: #CB202D;
    margin-top: 0;
}

/* Cuisine Pill Tags */
.cuisine-tag {
    display: inline-block;
    background: #FDECEA;
    color: #CB202D;
    border: 1px solid #F5B7B1;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 12px;
    font-weight: 600;
    margin: 2px 4px 2px 0;
}

/* Prediction Result Boxes */
.predict-box {
    padding: 1.6rem 2rem;
    border-radius: 16px;
    text-align: center;
    margin-top: 1rem;
}
.success-box {
    background: #EDFAF3;
    border: 2px solid #2ECC71;
    color: #145A32;
}
.fail-box {
    background: #FEF2F2;
    border: 2px solid #E23744;
    color: #78281F;
}

/* Zone Banner */
.zone-card {
    padding: 1.6rem 2rem;
    border-radius: 16px;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

# ── Load Models & Data ────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    rf      = joblib.load(os.path.join(BASE_DIR, "models", "rf_model.pkl"))
    km      = joblib.load(os.path.join(BASE_DIR, "models", "kmeans_model.pkl"))
    scaler  = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))
    area_df = joblib.load(os.path.join(BASE_DIR, "models", "area_df.pkl"))
    return rf, km, scaler, area_df

@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE_DIR, "..", "data", "zomato_feature_engineered.csv"))
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df["delivery_ratings"] = pd.to_numeric(df["delivery_ratings"], errors="coerce")
    df["dinner_ratings"]   = pd.to_numeric(df["dinner_ratings"],   errors="coerce")
    # Matches 04_ml_models target definition
    df["high_rated"] = (df["dinner_ratings"] >= 4.0).astype(int)
    return df

rf, km, scaler, area_df = load_models()
df = load_data()

# Exact 11 features used to train rf_model.pkl in 04_ml_models
FEATURES = [
    'delivery_reviews', 'averagecost', 'ishomedelivery',
    'istakeaway', 'isindoorseating', 'isvegonly', 'cuisine_count',
    'restaurant_density', 'demand_score', 'opportunity_score', 'area_avg_rating'
]

ZONE_STYLE = {
    "Growth Opportunity":          ("#27AE60", "#EDFAF3", "🚀 High customer demand with low competition — ideal spot to launch a new restaurant!"),
    "Saturated Market":            ("#E23744", "#FEF2F2", "🔥 Heavy customer demand, but packed with established competitors."),
    "Underserved Area":            ("#D4AC0D", "#FEF9E7", "🌱 Low restaurant count and lower current demand — emerging neighborhood."),
    "High Competition Low Demand": ("#E67E22", "#FDF2E9", "⚠️ Many existing restaurants competing for limited customer volume."),
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 0.5rem 0;'>
        <span style='font-size: 2.6rem;'>🍽️</span>
        <h2 style='margin: 0.2rem 0 0 0; color: #E23744;'>Zomato Intelligence</h2>
        <p style='font-size: 12px; color: #888; margin-top: 2px;'>Bangalore Food Market Analytics</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "Explore Dashboard",
        ["🏠 Market Overview", "🤖 Predict Success", "🗺️ Area Clustering"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("""
    <div style='background:#FFF9F9; border:1px solid #FADBD8; border-radius:10px; padding:12px; font-size:12px; color:#555; line-height:1.7;'>
        <b>👩‍💻 Built by Anjali</b><br>
        • <b>Models:</b> Random Forest & K-Means<br>
        • <b>Raw Records:</b> 8,923 listings<br>
        • <b>Cleaned Dataset:</b> 3,448 restaurants<br>
        • <b>City:</b> Bangalore, India
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Market Overview
# ════════════════════════════════════════════════════════════════════════════
if page == "🏠 Market Overview":
    st.markdown("""
    <div class='hero-banner'>
        <h1>🍽️ Zomato Market Intelligence</h1>
        <p>End-to-End Machine Learning Pipeline — Predicting Restaurant Success & Discovering Expansion Zones in Bangalore</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class='metric-card'>
            <div class='label'>Cleaned Restaurants</div>
            <div class='value'>{len(df):,}</div>
            <div class='sub'>from 8,923 raw records</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class='metric-card'>
            <div class='label'>Model Accuracy</div>
            <div class='value'>80.7%</div>
            <div class='sub'>Random Forest Classifier</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class='metric-card'>
            <div class='label'>Areas Segmented</div>
            <div class='value'>{len(area_df)}</div>
            <div class='sub'>into 4 market zones</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        growth_count = int((area_df["market_zone"] == "Growth Opportunity").sum())
        st.markdown(f"""<div class='metric-card'>
            <div class='label'>Growth Hotspots</div>
            <div class='value'>{growth_count}</div>
            <div class='sub'>high-opportunity zones</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""<div class='info-card'>
            <h4>🤖 Restaurant Success Predictor</h4>
            <p style='font-size:14px; color:#444;'>
            Pick any restaurant in Bangalore to automatically pull its operational metrics
            and test whether our Random Forest model predicts a <b>High Rating (≥ 4.0★)</b>.
            </p>
            <ul style='font-size:13px; color:#555; margin-bottom:0;'>
                <li><b>Algorithm:</b> Random Forest (100 trees, balanced)</li>
                <li><b>Inputs:</b> 11 engineered & operational features</li>
                <li><b>Test Accuracy:</b> 80.7% across 690 holdout restaurants</li>
            </ul>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class='info-card'>
            <h4>🗺️ Area Market Zone Classifier</h4>
            <p style='font-size:14px; color:#444;'>
            Explore how Bangalore's 147 neighborhoods group together based on competition density,
            customer demand, and opportunity scores.
            </p>
            <ul style='font-size:13px; color:#555; margin-bottom:0;'>
                <li><b>Algorithm:</b> K-Means Clustering (K = 4)</li>
                <li><b>Segments:</b> Growth Opportunity · Saturated · Underserved · High Competition</li>
                <li><b>Goal:</b> Pinpoint untapped areas for new restaurant launches</li>
            </ul>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📊 What Drives Restaurant Success? (Feature Importance)")

    feat_imp = pd.DataFrame({
        'Feature': [f.replace("_", " ").title() for f in FEATURES],
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=True)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = ['#E23744' if v > 0.1 else '#5C768D' for v in feat_imp['Importance']]
    bars = ax.barh(feat_imp['Feature'], feat_imp['Importance'], color=colors, height=0.62)
    ax.set_xlabel('Relative Importance Score', fontsize=10, color='#444')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(left=False, labelsize=9.5)
    ax.set_facecolor('#FAFAFA')
    fig.patch.set_facecolor('#FAFAFA')
    ax.axvline(0.1, color='#E23744', linestyle='--', alpha=0.5, label='High Impact Threshold (> 0.10)')
    ax.legend(fontsize=9, frameon=False)
    for bar, val in zip(bars, feat_imp['Importance']):
        ax.text(
            val + 0.003,
            bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}',
            va='center',
            fontsize=9,
            fontweight='bold',
            color='#333'
        )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Predict Success
# ════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Predict Success":
    st.markdown("""
    <div class='hero-banner'>
        <h1>🤖 Restaurant Success Predictor</h1>
        <p>Select a Bangalore restaurant to inspect its profile and run a live Random Forest rating prediction</p>
    </div>
    """, unsafe_allow_html=True)

    valid_df = df.dropna(subset=FEATURES + ['name', 'area', 'cuisines', 'high_rated', 'dinner_ratings'])
    restaurant_names = sorted(valid_df['name'].unique().tolist())
    selected = st.selectbox("🔍 Search or select a restaurant:", restaurant_names)

    if selected:
        matches = valid_df[valid_df['name'] == selected]
        if len(matches) > 1:
            selected_area = st.selectbox("📍 Multiple branches found — choose branch location:", matches['area'].unique())
            row = matches[matches['area'] == selected_area].iloc[0]
        else:
            row = matches.iloc[0]

        # Cuisine Pills
        cuisines_list = [c.strip().title() for c in str(row['cuisines']).split(",") if c.strip()]
        tags_html = "".join([f"<span class='cuisine-tag'>{c}</span>" for c in cuisines_list])
        st.markdown(
            f"**📍 Location:** {row['area']} &nbsp;&nbsp;|&nbsp;&nbsp; **🍴 Cuisines:** {tags_html}",
            unsafe_allow_html=True
        )
        st.markdown("")

        # Key Metrics Grid
        st.markdown("#### 📋 Restaurant & Market Profile")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg Cost for Two",   f"₹{int(row['averagecost'])}")
        c2.metric("Delivery Reviews",   f"{int(row['delivery_reviews']):,}")
        c3.metric("Cuisine Variety",    f"{int(row['cuisine_count'])} types")
        c4.metric("Area Avg Rating",    f"{row['area_avg_rating']:.2f} ★")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Demand Score",       f"{row['demand_score']:,.0f}")
        c2.metric("Opportunity Score",  f"{row['opportunity_score']:,.1f}")
        c3.metric("Area Competition",   f"{int(row['restaurant_density'])} places")
        c4.metric("Veg Only",           "🌿 Pure Veg" if row['isvegonly'] else "🍗 Veg & Non-Veg")

        c1, c2, c3, _ = st.columns(4)
        c1.metric("Home Delivery",      "✅ Available" if row['ishomedelivery']  else "❌ No")
        c2.metric("Takeaway",           "✅ Available" if row['istakeaway']      else "❌ No")
        c3.metric("Indoor Seating",     "✅ Available" if row['isindoorseating'] else "❌ No")

        st.markdown("---")

        # Model Prediction
        X_input = pd.DataFrame([row[FEATURES]])
        pred = int(rf.predict(X_input)[0])
        proba = rf.predict_proba(X_input)[0]
        confidence = proba[pred] * 100
        actual_label = int(row['high_rated'])
        actual_rating = row['dinner_ratings']

        col_pred, col_act = st.columns(2)
        with col_pred:
            if pred == 1:
                st.markdown(f"""
                <div class='predict-box success-box'>
                    <div style='font-size:13px; font-weight:600; text-transform:uppercase; letter-spacing:0.06em;'>🤖 Model Prediction</div>
                    <h3 style='margin:0.4rem 0;'>🌟 High-Rated Success (≥ 4.0★)</h3>
                    <p style='margin:0; font-size:14px;'>Model Confidence: <b>{confidence:.1f}%</b></p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='predict-box fail-box'>
                    <div style='font-size:13px; font-weight:600; text-transform:uppercase; letter-spacing:0.06em;'>🤖 Model Prediction</div>
                    <h3 style='margin:0.4rem 0;'>📉 Standard / Lower Rated (&lt; 4.0★)</h3>
                    <p style='margin:0; font-size:14px;'>Model Confidence: <b>{confidence:.1f}%</b></p>
                </div>
                """, unsafe_allow_html=True)

        with col_act:
            box_class = "success-box" if actual_label == 1 else "fail-box"
            status_text = "🌟 High-Rated (≥ 4.0★)" if actual_label == 1 else "📉 Below 4.0★"
            match_badge = "✅ Prediction Matched Reality!" if pred == actual_label else "⚠️ Model Missed This One"
            st.markdown(f"""
            <div class='predict-box {box_class}'>
                <div style='font-size:13px; font-weight:600; text-transform:uppercase; letter-spacing:0.06em;'>📊 Actual Zomato Rating</div>
                <h3 style='margin:0.4rem 0;'>{actual_rating:.1f} ★ — {status_text}</h3>
                <p style='margin:0; font-size:14px;'><b>{match_badge}</b></p>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Area Clustering
# ════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Area Clustering":
    st.markdown("""
    <div class='hero-banner'>
        <h1>🗺️ Bangalore Area Market Segmentation</h1>
        <p>K-Means clustering across 147 Bangalore neighborhoods to identify high-demand, low-competition expansion zones</p>
    </div>
    """, unsafe_allow_html=True)

    areas = sorted(area_df['area'].unique().tolist())
    selected_area = st.selectbox("📍 Select a Bangalore neighborhood or mall:", areas)

    if selected_area:
        area_row = area_df[area_df['area'] == selected_area].iloc[0]
        zone = area_row['market_zone']
        border_color, bg_color, zone_desc = ZONE_STYLE.get(
            zone, ("#555", "#F5F5F5", "Market segment details.")
        )

        st.markdown(f"""
        <div class='zone-card' style='background:{bg_color}; border:2px solid {border_color};'>
            <div style='font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:0.07em; color:{border_color};'>
                Market Zone Classification
            </div>
            <h2 style='margin:0.3rem 0; color:#1C1C1C;'>{zone}</h2>
            <p style='margin:0; font-size:14px; color:#444;'>{zone_desc}</p>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Competing Restaurants", int(area_row['restaurant_count']))
        c2.metric("Avg Delivery Rating",   f"{area_row['avg_delivery_rating']:.2f} ★")
        c3.metric("Avg Demand Score",      f"{area_row['avg_demand_score']:,.0f}")
        c4.metric("Avg Cost for Two",      f"₹{int(area_row['avg_cost'])}")

        st.markdown("---")
        col_chart, col_table = st.columns([1.3, 1])

        with col_chart:
            st.markdown("#### 📈 Competition vs. Customer Demand Map")
            fig, ax = plt.subplots(figsize=(7.5, 5))
            for z_name, grp in area_df.groupby("market_zone"):
                c_hex = ZONE_STYLE.get(z_name, ("#888", "", ""))[0]
                ax.scatter(
                    grp["restaurant_count"], grp["avg_demand_score"],
                    label=z_name, color=c_hex, alpha=0.75, s=65, edgecolors="white", linewidth=0.5
                )
            # Highlight the currently selected area
            if selected_area:
                ax.scatter(
                    [area_row["restaurant_count"]], [area_row["avg_demand_score"]],
                    color="#111111", s=220, marker="*", zorder=10, label=f"Selected: {selected_area}"
                )
            ax.set_xlabel("Number of Restaurants (Competition)", fontsize=10)
            ax.set_ylabel("Average Demand Score", fontsize=10)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_facecolor('#FAFAFA')
            fig.patch.set_facecolor('#FAFAFA')
            ax.legend(fontsize=8.5, loc="upper right", frameon=True, facecolor="white")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with col_table:
            st.markdown("#### 🚀 Top Growth Opportunity Areas")
            st.caption("Best neighborhoods for opening a new restaurant (high demand, low competition):")
            growth_df = (
                area_df[area_df["market_zone"] == "Growth Opportunity"]
                [["area", "restaurant_count", "avg_demand_score", "avg_delivery_rating"]]
                .sort_values("avg_demand_score", ascending=False)
                .rename(columns={
                    "area": "Area",
                    "restaurant_count": "Places",
                    "avg_demand_score": "Demand",
                    "avg_delivery_rating": "Avg Rating"
                })
            )
            growth_df["Demand"] = growth_df["Demand"].round(0).astype(int)
            growth_df["Avg Rating"] = growth_df["Avg Rating"].round(2)
            html_table = growth_df.head(10).to_html(index=False, border=0)
            html_table = html_table.replace(
                '<table class="dataframe">',
                '<table style="width:100%; border-collapse:collapse; font-size:13px; text-align:left;">'
            ).replace(
                '<th>',
                '<th style="background-color:#E23744; color:white; padding:8px 10px;">'
            ).replace(
                '<td>',
                '<td style="padding:7px 10px; border-bottom:1px solid #EEE;">'
            )
            st.markdown(html_table, unsafe_allow_html=True)

