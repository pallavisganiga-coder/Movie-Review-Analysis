import streamlit as st
import joblib
import re

# Load saved models
model = joblib.load("movie_sentiment_model.pk1")
tfidf = joblib.load("movie_tfidf.pk1")

def clean_text(review):
    review = str(review).lower()
    review = re.sub(r"<.*?>", " ", review)
    review = re.sub(r"[^a-z\s]", " ", review)
    review = re.sub(r"\s+", " ", review).strip()
    return review

st.title("Movie Review Sentiment Analysis")

st.write("Enter your movie review below.")

review = st.text_area("Movie Review")

if st.button("Predict Sentiment"):
    if review.strip():
        cleaned = clean_text(review)
        vector = tfidf.transform([cleaned])
        prediction = model.predict(vector)[0]

        if prediction == "positive":
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")
    else:
        st.warning("Please enter a review.")
