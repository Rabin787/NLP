import streamlit as st
from Predict import predict_category

# Set the title of the app
st.title("News Article Classifier")
# File uploader for PDF files
uploaded_file =st.file_uploader("Upload a pdf file for classification", type=["pdf"])
if uploaded_file is not None:
    import PyPDF2
    # Read the PDF file
    pdf_reader=PyPDF2.PdfReader(uploaded_file)
    text=""
    for page_num in range(len(pdf_reader.pages)):
        page=pdf_reader.pages[page_num]
        text+=page.extract_text()
    # Display the extracted text
    st.subheader("Extracted Text:")
    st.write(text)
    # Predict the category of the extracted text
    category=predict_category(text)
    # Display the predicted category
    st.subheader("Predicted Category:")
    st.write(category)
    st.success(f"The predicted category is: {category}")
