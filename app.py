import streamlit as st
import pickle
import numpy as np
from scipy.sparse import hstack
from datetime import datetime
import matplotlib.pyplot as plt

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="Fake Job Detector", layout="wide")

# ---------- PREMIUM CSS ----------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}
.title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    color: #00FFD1;
    margin-bottom: 30px;
}
.block-container {
    background-color: rgba(30, 30, 47, 0.85);
    padding: 30px;
    border-radius: 20px;
}
.stButton>button {
    background: linear-gradient(90deg, #00FFD1, #00C9FF);
    color: black;
    font-size: 18px;
    border-radius: 12px;
    height: 50px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# ---------- LOAD MODEL ----------
model = pickle.load(open('model.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))

# ---------- SESSION HISTORY ----------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------- TITLE ----------
st.markdown('<div class="title">🚨 Fake Job Detection System</div>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

# ---------- INPUT ----------
with col1:
    st.subheader("📝 Enter Job Details")

    title = st.text_input("💼 Job Title")
    description = st.text_area("📝 Job Description")
    requirements = st.text_area("📋 Requirements")
    benefits = st.text_area("🎁 Benefits")

    if st.button("🔍 Analyze Job"):

        with st.spinner("Analyzing job posting..."):

            text = title + " " + description + " " + requirements + " " + benefits
            text_features = tfidf.transform([text])

            desc_length = len(description)
            uppercase_ratio = sum(1 for c in description if c.isupper()) / (len(description) + 1)
            special_char_count = sum(1 for c in description if c in "!$%")

            struct = np.array([[1, 0, 0, desc_length, uppercase_ratio, special_char_count]])
            final_input = hstack([text_features, struct])

            prediction = model.predict(final_input)[0]
            prob = model.predict_proba(final_input)[0]

            fake_prob = prob[1]
            real_prob = prob[0]

            result = "FAKE" if prediction == 1 else "GENUINE"

            # Save history
            st.session_state.history.append({
                "title": title,
                "result": result,
                "time": datetime.now().strftime("%H:%M:%S")
            })

        st.markdown("---")

        # ---------- RESULT ----------
        if result == "FAKE":
            st.error(f"⚠️ FAKE Job Detected ({fake_prob*100:.2f}% confidence)")
        else:
            st.success(f"✅ Genuine Job ({real_prob*100:.2f}% confidence)")

        # ---------- PIE CHART ----------
                # ---------- PIE CHART ----------
        st.subheader("📊 Prediction Confidence")

        # Center the chart
        col_c1, col_c2, col_c3 = st.columns([1, 2, 1])

        with col_c2:
            fig, ax = plt.subplots(figsize=(3, 3))

            labels = ["Genuine", "Fake"]
            values = [real_prob, fake_prob]
            colors = ["#00FFB3", "#FF4B4B"]

            ax.pie(
                values,
                labels=labels,
                autopct='%1.0f%%',
                colors=colors,
                startangle=90,
                textprops={'fontsize': 10}
            )

            ax.axis('equal')

            st.pyplot(fig, use_container_width=False) # 👈 IMPORTANT

# ---------- HISTORY ----------
with col2:
    st.subheader("📜 Search History")

    if len(st.session_state.history) == 0:
        st.write("No history yet")
    else:
        for item in reversed(st.session_state.history[-5:]):
            icon = "🔴" if item["result"] == "FAKE" else "🟢"
            st.markdown(f"""
            {icon} **{item['title']}**  
            Result: {item['result']}  
            Time: {item['time']}
            """)

    if st.button("🗑 Clear History"):
        st.session_state.history = []