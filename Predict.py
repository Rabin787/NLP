import pandas as pd
import joblib
from preprocess_text import preprocess

# Load the trained model and vectorizer
model=joblib.load('naive_bayes_model.pkl')
vectorizer=joblib.load('tfidf_vectorizer.pkl')

def predict_category(text):
    # Preprocess the input text
    cleaned_text=preprocess(text)
    # Transform the text using the loaded vectorizer
    text_vector=vectorizer.transform([cleaned_text])
    # Predict the category using the loaded model
    prediction=model.predict(text_vector)
    return prediction[0]