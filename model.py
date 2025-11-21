#import necessary libraries
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
from preprocess_text import preprocess

#Load Dataset
data=pd.read_csv("bbc_data.csv")


#Preprocess the text data
data['cleaned_text']=data['data'].apply(preprocess)

#Feature Extraction using TF-IDF
vectorizer=TfidfVectorizer()
X=vectorizer.fit_transform(data['cleaned_text'])
y=data['labels']

#Split the dataset into training and testing sets
X_train, X_test, y_train, y_test=train_test_split(X, y, test_size=0.2, random_state=42)

#Train the Naive Bayes Classifier
model=MultinomialNB()
model.fit(X_train, y_train)

#Make predictions on the test set
y_pred=model.predict(X_test)

#Evaluate the model
accuracy=accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy*100:.2f}%")
print("Classification Report:")
print(classification_report(y_test, y_pred))

#Save the trained model and vectorizer
joblib.dump(model, 'naive_bayes_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')




