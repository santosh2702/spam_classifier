import streamlit as st
import joblib

# Load the trained model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Spam Detector", page_icon="📧")
st.title("📧 Spam Message Classifier")
st.write("Enter a message below and I'll tell you if it's spam or not.")

# User input
user_input = st.text_area("Your message:", height=150)

if st.button("Classify"):
    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:
        # Transform input using the same vectorizer
        input_vec = vectorizer.transform([user_input])
        prediction = model.predict(input_vec)[0]
        probability = model.predict_proba(input_vec)[0]
        
        if prediction == 1:
            st.error(f"🚨 SPAM (confidence: {probability[1]:.2%})")
        else:
            st.success(f"✅ NOT SPAM (confidence: {probability[0]:.2%})")
        
        # Show which words were most important (bonus learning)
        # Get feature names and the input vector's values
        feature_names = vectorizer.get_feature_names_out()
        input_array = input_vec.toarray()[0]
        top_indices = input_array.argsort()[-5:][::-1]
        important_words = [(feature_names[i], input_array[i]) for i in top_indices if input_array[i] > 0]
        if important_words:
            st.write("**Top words that influenced this decision:**")
            for word, score in important_words:
                st.write(f"- {word}: {score:.3f}")