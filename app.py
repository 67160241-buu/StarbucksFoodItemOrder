import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

st.set_page_config(
    page_title="Starbucks Food Order Predictor",
    page_icon="🥐",
    layout="wide"
)

# ── Load model & data ────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv("starbucks_customer_ordering_patterns.csv")
    df["has_food_item"] = df["has_food_item"].astype(int)
    return df

md    = load_model()
model = md["model"]
fi    = md["feature_importances"]
df    = load_data()

# ── Sidebar ──────────────────────────────────
st.sidebar.title("🥐 Food Order Predictor")
st.sidebar.caption("Starbucks ML Project")
st.sidebar.divider()
page = st.sidebar.radio("Navigation", ["🔮 Predict", "📊 EDA", "📈 Feature Importance"])
st.sidebar.divider()
st.sidebar.markdown("**Model Info**")
st.sidebar.caption(md["model_name"])
st.sidebar.metric("F1-score", f"{md['test_f1']:.4f}")
st.sidebar.metric("ROC-AUC",  f"{md['test_auc']:.4f}")
st.sidebar.metric("Accuracy", f"{md['test_accuracy']:.4f}")
st.sidebar.divider()
st.sidebar.caption("⚠️ Disclaimer: โมเดลนี้สร้างเพื่อการศึกษาเท่านั้น ผลลัพธ์ไม่ใช่คำแนะนำเชิงธุรกิจจริง")

# ════════════════════════════════════════════
# Page 1: Predict
# ════════════════════════════════════════════
if page == "🔮 Predict":
    st.title("🔮 Will This Customer Order Food?")
    st.caption("กรอกข้อมูลออเดอร์เพื่อทำนายว่าลูกค้าจะสั่งอาหารด้วยหรือไม่")
    st.divider()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("🛒 Order")
        channel = st.selectbox(
            "Order Channel",
            ["Mobile App", "Drive-Thru", "In-Store Cashier", "Kiosk"],
            help="ช่องทางที่ลูกค้าใช้สั่ง"
        )
        cart_size   = st.slider("Cart Size (items)", 1, 10, 3)
        custom      = st.slider("Customizations", 0, 10, 2)
        spend       = st.number_input("Total Spend (USD)", 3.5, 50.0, 14.0, step=0.5)
        wait        = st.slider("Fulfillment Time (min)", 1.0, 12.0, 4.5, step=0.1)

    with c2:
        st.subheader("🏪 Store")
        drink       = st.selectbox("Drink Category",
            ["Espresso", "Frappuccino", "Tea", "Refresher", "Brewed Coffee", "Other"])
        location    = st.selectbox("Store Location", ["Urban", "Suburban", "Rural"])
        region      = st.selectbox("Region",
            ["West", "Southeast", "Southwest", "Midwest", "Northeast"])
        order_ahead = st.checkbox("Order Ahead?", help="สั่งล่วงหน้าหรือไม่")
        sat_score   = st.slider("Customer Satisfaction (1-5)", 1, 5, 4)

    with c3:
        st.subheader("👤 Customer")
        age     = st.selectbox("Age Group", ["18-24", "25-34", "35-44", "45-54", "55+"])
        gender  = st.selectbox("Gender",
            ["Female", "Male", "Non-binary", "Prefer not to say"])
        rewards = st.checkbox("Rewards Member?")
        dow     = st.selectbox("Day of Week",
            ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])

    st.divider()

    if spend < cart_size * 3.0:
        st.warning(f"⚠️ Total spend (${spend:.2f}) ต่ำผิดปกติสำหรับ {cart_size} items")

    if st.button("🔮 Predict", type="primary", use_container_width=True):
        X = pd.DataFrame([{
            "day_of_week": dow, "order_channel": channel,
            "store_location_type": location, "region": region,
            "customer_age_group": age, "customer_gender": gender,
            "drink_category": drink, "cart_size": cart_size,
            "num_customizations": custom, "total_spend": spend,
            "fulfillment_time_min": wait, "customer_satisfaction": sat_score,
            "is_rewards_member": int(rewards), "order_ahead": int(order_ahead),
        }])

        pred  = model.predict(X)[0]
        probs = model.predict_proba(X)[0]

        col_res, col_chart = st.columns([1, 2])

        with col_res:
            if pred == 1:
                st.markdown("""
                <div style='text-align:center;padding:28px;background:#fef9f0;
                border-radius:12px;border:2px solid #e67e22'>
                <div style='font-size:56px'>🥐</div>
                <div style='font-size:24px;font-weight:bold;color:#e67e22'>ORDER FOOD</div>
                <div style='font-size:12px;color:#888'>likely to add food item</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style='text-align:center;padding:28px;background:#f0f4ff;
                border-radius:12px;border:2px solid #2980b9'>
                <div style='font-size:56px'>☕</div>
                <div style='font-size:24px;font-weight:bold;color:#2980b9'>DRINK ONLY</div>
                <div style='font-size:12px;color:#888'>unlikely to add food item</div>
                </div>""", unsafe_allow_html=True)
            st.metric("Confidence", f"{max(probs)*100:.1f}%")

        with col_chart:
            fig, ax = plt.subplots(figsize=(6, 2.2))
            ax.barh(["Drink Only", "Order Food"],
                    [probs[0]*100, probs[1]*100],
                    color=["#2980b9", "#e67e22"])
            ax.set_xlim(0, 100)
            ax.set_xlabel("Probability (%)")
            for i, v in enumerate(probs):
                ax.text(v*100 + 1, i, f"{v*100:.1f}%", va="center", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        st.divider()
        tips = []
        if spend > 18:
            tips.append("💰 High spender — good candidate for food upsell")
        if cart_size >= 4:
            tips.append("🛒 Large order — suggest adding a snack bundle")
        if pred == 0 and channel == "Mobile App":
            tips.append("📱 Mobile App user — show food recommendations in-app")
        if pred == 1:
            tips.append("✅ โปรไฟล์นี้มีแนวโน้มสั่งอาหาร — เตรียม inventory ล่วงหน้าได้")
        for tip in tips:
            st.info(tip)

# ════════════════════════════════════════════
# Page 2: EDA
# ════════════════════════════════════════════
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Orders",   f"{len(df):,}")
    m2.metric("Has Food",       f"{df['has_food_item'].sum():,}")
    m3.metric("Food Rate",      f"{df['has_food_item'].mean():.1%}")
    m4.metric("Missing Values", "0")

    st.divider()
    st.subheader("Target Distribution")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    counts = df["has_food_item"].value_counts().sort_index()
    axes[0].bar(["Drink Only (0)", "Has Food (1)"], counts.values,
                color=["#2980b9", "#e67e22"], edgecolor="white")
    axes[0].set_title("has_food_item", fontweight="bold")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 400, f"{v:,}\n({v/len(df)*100:.1f}%)", ha="center")

    for val, color, label in [(0,"#2980b9","Drink Only"),(1,"#e67e22","Has Food")]:
        axes[1].hist(df[df["has_food_item"]==val]["total_spend"],
                     bins=40, alpha=0.6, color=color, label=label, density=True)
    axes[1].set_title("Total Spend Distribution", fontweight="bold")
    axes[1].set_xlabel("USD")
    axes[1].legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.divider()
    st.subheader("Food Order Rate by Feature")
    feat = st.selectbox("เลือก feature", [
        "order_channel", "customer_age_group", "store_location_type",
        "drink_category", "is_rewards_member", "order_ahead", "region"
    ])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    rates = df.groupby(feat)["has_food_item"].mean().sort_values()
    ax.barh(rates.index.astype(str), rates.values * 100,
            color=plt.cm.Oranges(rates.values / rates.max() * 0.8 + 0.2))
    ax.axvline(df["has_food_item"].mean()*100, color="red", linestyle="--",
               label=f"Overall {df['has_food_item'].mean():.1%}")
    ax.set_xlabel("% Orders with Food")
    ax.set_title(f"Food Order Rate by {feat}", fontweight="bold")
    ax.legend()
    for i, v in enumerate(rates.values):
        ax.text(v*100 + 0.3, i, f"{v:.1%}", va="center", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════
# Page 3: Feature Importance (Bonus)
# ════════════════════════════════════════════
else:
    st.title("📈 Feature Importance")
    st.caption("Features ที่โมเดลให้ความสำคัญในการทำนาย")

    fi_df = pd.DataFrame(fi.items(), columns=["Feature","Importance"])\
              .sort_values("Importance")

    top_n = st.slider("แสดง Top N features", 5, len(fi_df), len(fi_df))
    fi_top = fi_df.tail(top_n)

    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.45)))
    colors = plt.cm.Oranges(fi_top["Importance"].values / fi_top["Importance"].max() * 0.8 + 0.2)
    ax.barh(fi_top["Feature"], fi_top["Importance"], color=colors)
    ax.set_title("Feature Importance", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    for bar, v in zip(ax.patches, fi_top["Importance"]):
        ax.text(v + 0.002, bar.get_y() + bar.get_height()/2,
                f"{v:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.divider()
    st.subheader("Business Interpretation")
    interp = {
        "total_spend":           "💰 ยอดใช้จ่ายสูง → มักสั่งอาหารด้วย",
        "cart_size":             "🛒 สั่งหลาย items → โอกาสเพิ่มอาหารสูง",
        "num_customizations":    "✏️ Customize มาก → engaged customer มักสั่งครบ",
        "order_channel":         "📱 Mobile App → เห็น food recommendation ได้ง่าย",
        "customer_satisfaction": "⭐ ลูกค้าพอใจมักกลับมาและสั่งมากกว่า",
    }
    for _, row in fi_df.sort_values("Importance", ascending=False).head(5).iterrows():
        msg = interp.get(row["Feature"], "มีผลต่อการทำนาย")
        st.info(f"**{row['Feature']}** ({row['Importance']:.4f}) — {msg}")

    st.divider()
    st.subheader("All Features")
    st.dataframe(
        fi_df.sort_values("Importance", ascending=False).reset_index(drop=True),
        use_container_width=True
    )
