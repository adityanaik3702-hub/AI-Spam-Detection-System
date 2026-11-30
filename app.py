
import streamlit as st
import joblib
from pathlib import Path
from datetime import datetime

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "spam_classifier.pkl"

st.set_page_config(
    page_title="AI Spam Detection",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Session history
if "history" not in st.session_state:
    st.session_state.history = []

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
}
div[data-testid="stMetric"] {
    background: #1e293b;
    color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #475569;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricValue"] {
    color: white;
}
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("🛡️ SpamGuard AI")
    st.caption("Machine Learning Message Security")
    st.divider()

    st.subheader("About Project")
    st.write("An AI-powered application that identifies spam messages using Natural Language Processing.")

    st.subheader("Technology")
    st.write("""
    - Python
    - Scikit-learn
    - TF-IDF
    - Naive Bayes
    - Streamlit
    """)

    st.divider()
    st.caption("Developed as an ML classification project.")

# Main heading
st.title("AI-Powered Spam Detection")
st.write("Analyze SMS messages and identify potentially unwanted messages.")

st.divider()

# Dashboard metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Accuracy", "97.04%")

with col2:
    st.metric("Training Dataset", "5,572")

with col3:
    st.metric("ML Algorithm", "Naive Bayes")

st.divider()

# Message analysis
st.subheader("📩 Message Analyzer")

message = st.text_area(
    "Enter your SMS message",
    placeholder="Example: Congratulations! You won a free prize. Click here...",
    height=150
)

col1, col2 = st.columns([1, 1])

with col1:
    analyze = st.button(
        "🔍 Analyze Message",
        use_container_width=True,
        type="primary"
    )

with col2:
    clear = st.button(
        "Clear Message",
        use_container_width=True
    )

if clear:
    st.rerun()

if analyze:
    if not message.strip():
        st.warning("Please enter a message before analyzing.")

    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]

        spam_probability = probabilities[1] * 100
        safe_probability = probabilities[0] * 100

        st.divider()
        st.subheader("📊 Analysis Result")

        result_col, confidence_col = st.columns(2)

        with result_col:
            if prediction == 1:
                st.error("⚠️ SPAM MESSAGE DETECTED")
                st.write("This message is classified as spam.")
            else:
                st.success("✅ NOT SPAM")
                st.write("This message is classified as legitimate.")

        with confidence_col:
            st.metric(
                "Prediction Confidence",
                f"{max(spam_probability, safe_probability):.2f}%"
            )

        st.write("Spam probability")
        st.progress(float(spam_probability / 100))

        st.write("Not Spam probability")
        st.progress(float(safe_probability / 100))

        st.session_state.history.insert(0, {
            "time": datetime.now().strftime("%H:%M:%S"),
            "message": message,
            "result": "Spam" if prediction == 1 else "Not Spam",
            "confidence": round(max(spam_probability, safe_probability), 2)
        })

# Recent analysis
st.divider()
st.subheader("📋 Recent Analysis History")

if st.session_state.history:
    for item in st.session_state.history[:5]:
        with st.expander(
            f"{item['result']} | {item['time']} | {item['confidence']}%"
        ):
            st.write(item["message"])
else:
    st.info("No messages analyzed in this session yet.")

st.divider()

st.caption(
    "SpamGuard AI | Built with Python, NLP, TF-IDF, "
    "Scikit-learn and Streamlit"
)
