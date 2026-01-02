# import streamlit as st, joblib
# @st.cache_resource
# def load(): return joblib.load("models/sentiment_nb.joblib")
# st.title("Sentiment demo")
# m = load()
# t = st.text_area("Enter a review:")
# if st.button("Analyze") and t.strip():
#     st.write("Prediction:", m.predict([t])[0])

# import ml_components
# import train_sentiment
# import streamlit as st, joblib, sys, os
# # Make sure project root is on sys.path
# sys.path.append(os.path.abspath("."))
# # import train_sentiment  # ensures NLTKPreprocessor exists

# @st.cache_resource
# def load():
#     return joblib.load("models/sentiment_nb.joblib")

# st.title("Sentiment demo")
# m = load()
# t = st.text_area("Enter a review:")
# if st.button("Analyze") and t.strip():
#     st.write("Prediction:", m.predict([t])[0])


# import ml_components

import os, sys, streamlit as st, joblib, nltk
# If you used a local nltk_data folder, keep this:
nltk.data.path.append(os.path.abspath("nltk_data"))
# Ensure current folder is importable and import the class module
sys.path.append(os.path.abspath("."))
import ml_components  # Critical: makes NLTKPreprocessor available during unpickle

@st.cache_resource
def load():
    return joblib.load("models/sentiment_nb.joblib")

st.title("Sentiment demo")
model = load()
text = st.text_area("Enter a review:")
if st.button("Analyze") and text.strip():
   st.write("Prediction:", model.predict([text])[0])
# if hasattr(model.named_steps['clf'], 'predict_proba'):
#     proba = model.predict_proba([text])[0]
#     labels = model.named_steps['clf'].classes_
#     st.write("Confidence:", {lbl: float(p) for lbl, p in zip(labels, proba)})