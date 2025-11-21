import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
def preprocess(text):
    # Convert to lowercase
    text= text.lower()
    # Remove punctuation and special characters
    text= re.sub(r'[^a-zA-Z\s]', '', text)
    #Tokenization
    tokens=word_tokenize(text)
    #Remove stopwords and lemmatization
    lemmatizer=WordNetLemmatizer()
    stop_words=set(stopwords.words('english'))
    cleaned_tokens=[lemmatizer.lemmatize(token) for token in tokens if token not in stop_words]
    return ' '.join(cleaned_tokens)