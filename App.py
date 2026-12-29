
import streamlit as st
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer 
import spacy
import re

nlp=spacy.load("en_core_web_sm")

def init_page() -> None:
    st.set_page_config(page_title="AI Project Dashboard", layout="wide")

def add_pages() -> None:
    pages = {
        "Home": home_page,
        "SMS Spam Detector": sms_spam_page,
        "Data preprocessing": data_preprocessing_page,
        "Model Training": model_training_page,
        "Model Testing": model_testing_page
    }

    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Go to", list(pages.keys()))
    
    pages[page]()

def home_page() -> None:
    st.title("Welcome to the AI Projects Dashboard")
    st.write("This dashboard contains multiple AI projects. You can navigate through the different pages using the buttons below.")
    st.write("### Available Pages:")
    st.write("- **Home**: Overview of the dashboard")
    st.write("- **SMS Spam Detector**: Detect if an SMS is spam or not using different models")
    st.write("- **Data preprocessing**: Understand the data cleaning process")
    st.write("- **Model Training**: Learn about the model training process")
    st.write("- **Model Testing**: See how the models were tested and their performance metrics")


def sms_spam_page() -> None:
    st.title("SMS Spam Detector")
    st.write("Enter the SMS text below to check if it's spam or not:")
    
    input_text = st.text_area("SMS Text")
    model_option = st.selectbox("Choose a model:", ["Logistic Regression", "Naive Bayes", "Random Forest" , "Linear SVC"])

    if st.button("Check SMS"):
        if input_text:
            # Load the selected model
            model_path = f'models/{model_option.lower().replace(" ", "_")}_model.pkl'
            model = joblib.load(model_path)
            tfidf_vectorizer = TfidfVectorizer()
            processed_text = preprocess_text(input_text)
            X = processed_text

            prediction = model.predict([X])[0]

            if prediction == 1:
                st.error("The SMS is likely Spam.")
            else:
                st.success("The SMS is likely Not Spam.")
        else:
            st.warning("Please enter some text to check.")

def data_preprocessing_page() -> None:
    st.title("Data Preprocessing")
    st.write("This page describes the data cleaning process used in the project.")
    st.write("### Steps Involved:")
    st.write("1. **Handling Missing Values**: Techniques to manage or impute missing data.")
    st.write("2. **Text Preprocessing**: Steps to clean and preprocess text data, such as removing punctuation, converting to lowercase, and tokenization.")
    st.write("3. **Feature Selection**: Methods used to select the most relevant features for model training.")

def model_training_page() -> None:
    st.title("Model Training")
    st.write("This page describes the model training process.")
    st.write("### Steps Involved:")
    st.write("1. **Data Splitting**: Splitting the data into training and validation sets.")
    st.write("2. **Model Selection**: Choosing different models to train.")
    st.write("3. **Training Process**: The process of training the models using the training data.")
    st.write("### Training Metrics:")
    st.write("Include metrics like accuracy, precision, recall, and F1-score for each model.")

def model_testing_page() -> None:
    st.title("Model Testing")
    st.write("This page describes the model testing process.")
    st.write("### Steps Involved:")
    st.write("1. **Test Data Preparation**: Preparing the test data for evaluation.")
    st.write("2. **Model Evaluation**: Evaluating the trained models using the test data.")
    st.write("### Testing Metrics:")
    st.write("Include metrics like accuracy, precision, recall, and F1-score, along with any relevant graphs or confusion matrices.")

def load_models():
    logistic_model = joblib.load('models/logistic_model.pkl')
    naive_bayes_model = joblib.load('models/naive_bayes_model.pkl')
    random_forest_model = joblib.load('models/random_forest_model.pkl')
    tfidf_vectorizer = TfidfVectorizer()
    return logistic_model, naive_bayes_model, random_forest_model, tfidf_vectorizer

def preprocess_text(text , lemma=WordNetLemmatizer() , Stopwords=set((set(nlp.Defaults.stop_words)|set(stopwords.words('english'))))):
    
    string = ""
    
    #lower casing
    text=text.lower()
    
    #simplifying text
    text=re.sub(r"i'm","i am",text)
    text=re.sub(r"he's","he is",text)
    text=re.sub(r"she's","she is",text)
    text=re.sub(r"that's","that is",text)
    text=re.sub(r"what's","what is",text)
    text=re.sub(r"where's","where is",text)
    text=re.sub(r"\'ll"," will",text)
    text=re.sub(r"\'ve"," have",text)
    text=re.sub(r"\'re"," are",text)
    text=re.sub(r"\'d"," would",text)
    text=re.sub(r"won't","will not",text)
    text=re.sub(r"can't","cannot",text)
    text=re.sub(r"n't"," not",text)
    
    
    #removing any special character
    text=re.sub(r"[-()\"#!@$%^&*{}?.,:]"," ",text)
    text=re.sub(r"\s+"," ",text)
    text=re.sub('[^A-Za-z0-9]+',' ', text)

    #replace numbers with 'num'
    text=re.sub(r"\d","num",text)

    #replace URL with 'url'
    text=re.sub(r"http\S+","url",text)
    
    for word in text.split():
        if word not in Stopwords:
            string+=lemma.lemmatize(word)+" "
    
    return string

def main() -> None:
    init_page()
    add_pages()

if __name__ == "__main__":
    main()
