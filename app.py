import streamlit as st
import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download NLTK data (important for Streamlit)
nltk.download('punkt')
nltk.download('stopwords')

# Load saved model
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Preprocess function
stop_words = set(stopwords.words('english'))

def preprocess(text):
    tokens = word_tokenize(str(text).lower())
    filtered = [word for word in tokens if word.isalnum() and word not in stop_words]
    return " ".join(filtered)

# Streamlit UI
st.title("📊 Sentiment Analysis Dashboard")

st.write("Enter a product review below to analyze its sentiment.")

# Single Review Prediction
review = st.text_area("Enter Review")

if st.button("Analyze Sentiment"):
    if review:
        clean_review = preprocess(review)
        vector = vectorizer.transform([clean_review])
        prediction = model.predict(vector)[0]
        probability = model.predict_proba(vector)[0]

        sentiment = "Positive 😊" if prediction == 1 else "Negative 😞"

        st.subheader("Prediction Result")
        st.write("Sentiment:", sentiment)
        st.write("Confidence:", round(max(probability) * 100, 2), "%")

        st.bar_chart({
            "Positive": probability[1],
            "Negative": probability[0]
        })

    else:
        st.warning("Please enter a review.")

# Batch CSV Upload
st.subheader("📂 Batch Prediction")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    if "review_text" in df.columns:
        df["clean_text"] = df["review_text"].apply(preprocess)
        X = vectorizer.transform(df["clean_text"])
        df["predicted_sentiment"] = model.predict(X)

        st.write(df.head())

        st.download_button(
            label="Download Results",
            data=df.to_csv(index=False),
            file_name="sentiment_results.csv",
            mime="text/csv"
        )
    else:
        st.error("CSV must contain 'review_text' column.")