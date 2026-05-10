
import streamlit as st
import pickle

# Load model
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# Title
st.title("Fake News Detection")

# Input box
news = st.text_area("Enter News")

# Button
if st.button("Check News"):

    vector = vectorizer.transform([news])

    prediction = model.predict(vector)

    if prediction[0] == 0:
        st.error("Fake News")
    else:
        st.success("Real News")
