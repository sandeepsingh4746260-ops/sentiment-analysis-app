import io
import joblib
import pandas as pd
import streamlit as st

# -----------------------------
# Load model and vectorizer
# -----------------------------
model = joblib.load("artifacts/model.pkl")
vectorizer = joblib.load("artifacts/vectorizer.pkl")

# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="🧠",
    layout="centered"
)

# -----------------------------
# Simple clean CSS
# -----------------------------
st.markdown(
    """
    <style>
        .main-title {
            font-size: 42px;
            font-weight: 800;
            text-align: center;
            color: #FFFFFF;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            text-align: center;
            color: #4b5563;
            font-size: 16px;
            margin-bottom: 1.2rem;
        }
        .card {
            padding: 18px;
            border-radius: 16px;
            background: #ffffff;
            border: 1px solid #e5e7eb;
            box-shadow: 0 6px 18px rgba(0,0,0,0.06);
            margin-top: 12px;
        }
        .positive {
            color: #16a34a;
            font-size: 34px;
            font-weight: 900;
        }
        .negative {
            color: #dc2626;
            font-size: 34px;
            font-weight: 900;
        }
        .confidence {
            color: #111827;
            font-size: 18px;
            margin-top: 6px;
        }
        .small-note {
            color: #6b7280;
            font-size: 14px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Helper functions
# -----------------------------
def predict_sentiment(text: str):
    text_vector = vectorizer.transform([text])
    proba = model.predict_proba(text_vector)[0]
    classes = model.classes_
    best_index = proba.argmax()

    label = classes[best_index]
    confidence = float(proba[best_index]) * 100
    return label, confidence

def analyze_dataframe(df: pd.DataFrame, text_column: str):
    results = []
    for idx, row in df.iterrows():
        text = "" if pd.isna(row[text_column]) else str(row[text_column]).strip()
        if text:
            label, confidence = predict_sentiment(text)
            emoji = "😊" if label == "Positive" else "😞"
            results.append({
                "Row": idx + 1,
                "Text": text,
                "Sentiment": f"{emoji} {label}",
                "Confidence (%)": round(confidence, 2)
            })
        else:
            results.append({
                "Row": idx + 1,
                "Text": "",
                "Sentiment": "Empty",
                "Confidence (%)": 0.0
            })
    return pd.DataFrame(results)

# -----------------------------
# Header
# -----------------------------
st.markdown('<div class="main-title">🧠 Sentiment Analysis App</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Analyze single text or upload a CSV file for batch prediction.</div>',
    unsafe_allow_html=True
)

tab1, tab2 = st.tabs(["Single Text", "CSV Upload"])

# -----------------------------
# TAB 1: Single Text
# -----------------------------
with tab1:
    st.subheader("Analyze One Text")
    user_input = st.text_area(
        "Enter text here",
        height=180,
        placeholder="Example: I love this movie, it was amazing."
    )

    if st.button("Analyze Single Text", use_container_width=True):
        if not user_input.strip():
            st.warning("Please enter some text.")
        else:
            label, confidence = predict_sentiment(user_input)
            emoji = "😊" if label == "Positive" else "😞"

            st.markdown(
                f"""
                <div class="card">
                    <div class="{ 'positive' if label == 'Positive' else 'negative' }">
                        {emoji} {label}
                    </div>
                    <div class="confidence">
                        Confidence: <b>{confidence:.2f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(confidence / 100)

            # Extra visible output so there is no doubt
            st.success(f"Prediction: {label}")
            st.write(f"Confidence: {confidence:.2f}%")

# -----------------------------
# TAB 2: CSV Upload
# -----------------------------
with tab2:
    st.subheader("Batch Sentiment Analysis from CSV")
    st.write("Upload a CSV file that has a text column like `text`, `review`, `comment`, or `sentence`.")

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.write("Preview of uploaded data:")
            st.dataframe(df.head(), use_container_width=True)

            # Find text columns
            possible_columns = [col for col in df.columns if df[col].dtype == "object"]

            if not possible_columns:
                st.error("No text column found in the CSV.")
            else:
                selected_column = st.selectbox("Select the text column", options=possible_columns)

                if st.button("Analyze CSV", use_container_width=True):
                    result_df = analyze_dataframe(df, selected_column)

                    st.success("CSV analysis completed")
                    st.dataframe(result_df, use_container_width=True)

                    positive_count = (result_df["Sentiment"].str.contains("Positive")).sum()
                    negative_count = (result_df["Sentiment"].str.contains("Negative")).sum()
                    empty_count = (result_df["Sentiment"] == "Empty").sum()

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Positive", int(positive_count))
                    c2.metric("Negative", int(negative_count))
                    c3.metric("Empty", int(empty_count))

                    # Simple chart
                    chart_df = result_df["Sentiment"].value_counts()
                    st.bar_chart(chart_df)

                    # Download result CSV
                    output_csv = result_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download Result CSV",
                        data=output_csv,
                        file_name="sentiment_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:
            st.error(f"Error reading CSV: {e}")