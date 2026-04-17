"""
Streamlit app for Toxic Comment Classification.
Interactive UI for predicting toxicity across 6 categories.
"""

import streamlit as st
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import re
from scipy.special import expit

st.set_page_config(
    page_title="Toxic Comment Classifier",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_DIR = Path('model')
MODEL_FILE = MODEL_DIR / 'model.pkl'
VECTORIZER_FILE = MODEL_DIR / 'vectorizer.pkl'

LABELS = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
LABEL_COLORS = {
    'toxic': 'red',
    'severe_toxic': 'darkred',
    'obscene': 'orange',
    'threat': 'purple',
    'insult': 'blue',
    'identity_hate': 'crimson'
}

SAMPLE_COMMENTS = [
    "You're an idiot and worthless. I hope something bad happens to you!",
    "This is a respectful and constructive comment about the topic.",
    "I completely disagree with your opinion, but let's discuss it civilly.",
]


@st.cache_resource
def load_model_and_vectorizer():
    try:
        vectorizer = joblib.load(VECTORIZER_FILE)
        model = joblib.load(MODEL_FILE)
        return vectorizer, model, None
    except FileNotFoundError as e:
        return None, None, f"Model files not found: {e}"


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    return text


def predict_toxicity(comment, vectorizer, model):
    cleaned_comment = clean_text(comment)
    if not cleaned_comment:
        return None, "Comment is empty after cleaning. Please enter a valid comment."

    comment_vec = vectorizer.transform([cleaned_comment])
    pred = model.predict(comment_vec)

    decision_scores = []
    for estimator in model.estimators_:
        score = estimator.decision_function(comment_vec)[0]
        prob = expit(score)
        decision_scores.append(prob)

    results = {}
    for i, label in enumerate(LABELS):
        results[label] = {
            'prediction': pred[0, i],
            'confidence': decision_scores[i]
        }
    return results, None


def main():
    with st.sidebar:
        st.title("ℹ️ About")
        st.markdown("""
        ### Toxic Comment Classifier
        This app detects toxic comments across 6 categories using machine learning.

        **Categories:**
        """)
        for label in LABELS:
            color = LABEL_COLORS[label]
            st.markdown(f"- :{color}[**{label.replace('_', ' ').title()}**]")

        st.markdown("""
        ---
        **How it works:**
        1. Enter or paste a comment
        2. Click "Analyze" to get predictions
        3. Review the toxicity scores and overall verdict
        4. Try the example button for a sample toxic comment

        **Dataset:** Jigsaw Toxic Comment Classification Challenge (Kaggle)
        """)

    st.title("🚨 Toxic Comment Classifier")

    vectorizer, model, error = load_model_and_vectorizer()
    if error:
        st.error(f"⚠️ {error}")
        st.info("""
        Please train the model first by running:
        ```bash
        python train.py
        ```
        **Setup Steps:**
        1. Download train.csv from: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data
        2. Place it in the `data/` folder
        3. Run `python train.py` to train the model
        4. Then refresh this app
        """)
        return

    st.subheader("📝 Enter Comment to Analyze")

    if 'user_comment' not in st.session_state:
        st.session_state.user_comment = ""

    col1, col2 = st.columns([4, 1])

    with col1:
        user_comment = st.text_area(
            "Paste your comment here:",
            value=st.session_state.user_comment,
            placeholder="Enter any text to analyze for toxic content...",
            height=100,
            label_visibility="collapsed",
            key="comment_input"
        )

    with col2:
        analyze_clicked = st.button("🔍 Analyze", use_container_width=True)
        example_clicked = st.button("📌 Try Example", use_container_width=True)

    # Handle example button with rerun
    if example_clicked:
        st.session_state.user_comment = SAMPLE_COMMENTS[0]
        st.rerun()

    # Analyze comment
    if analyze_clicked and user_comment.strip():
        results, error_msg = predict_toxicity(user_comment, vectorizer, model)

        if error_msg:
            st.error(f"Error: {error_msg}")
        else:
            toxic_labels = [label for label in LABELS if results[label]['prediction'] == 1]
            is_toxic = len(toxic_labels) > 0

            st.divider()
            st.subheader("📊 Analysis Results")

            if is_toxic:
                st.error("🚨 **VERDICT: TOXIC** - This comment contains toxic elements")
            else:
                st.success("✅ **VERDICT: CLEAN** - No toxic content detected")

            st.subheader("📈 Detailed Predictions")

            cols = st.columns(3)
            for idx, label in enumerate(LABELS):
                with cols[idx % 3]:
                    pred = results[label]['prediction']
                    confidence = results[label]['confidence']

                    if pred == 1:
                        status = "🔴 DETECTED"
                        status_color = "#ff4444"
                    else:
                        status = "🟢 NOT DETECTED"
                        status_color = "#44aa44"

                    # Fixed styling with explicit dark text
                    st.markdown(f"""
                    <div style="border: 2px solid {status_color}; padding: 12px; border-radius: 8px; background-color: #f0f0f0; color: #000000;">
                    <div style="font-weight: bold; color: #000000;">{label.replace('_', ' ').title()}</div>
                    <div style="margin-top: 8px; color: #000000;">{status}</div>
                    <div style="margin-top: 6px; font-size: 12px; color: #333333;">Confidence: {confidence:.1%}</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.subheader("📊 Confidence Scores")
            chart_data = pd.DataFrame({
                'Category': [label.replace('_', ' ').title() for label in LABELS],
                'Confidence': [results[label]['confidence'] for label in LABELS]
            })
            st.bar_chart(chart_data.set_index('Category'), use_container_width=True, height=300)

            st.subheader("📌 Summary")
            col1, col2, col3 = st.columns(3)
            with col1:
                toxic_count = len(toxic_labels)
                st.metric("Toxic Categories Detected", toxic_count, delta=None)
            with col2:
                avg_confidence = np.mean([results[label]['confidence'] for label in LABELS])
                st.metric("Average Confidence", f"{avg_confidence:.1%}", delta=None)
            with col3:
                max_confidence = max([results[label]['confidence'] for label in LABELS])
                st.metric("Peak Confidence", f"{max_confidence:.1%}", delta=None)

            if toxic_labels:
                st.info(f"**Detected toxicity in:** {', '.join([label.replace('_', ' ').title() for label in toxic_labels])}")

    elif analyze_clicked and not user_comment.strip():
        st.warning("⚠️ Please enter a comment to analyze")


if __name__ == "__main__":
    main()
