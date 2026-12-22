
import streamlit as st
import numpy as np
import re

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Page configuration
st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="📚",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model():
    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

model = load_model()

# Extract PDF text
def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text

# Split text
def split_text(text, chunk_size=500):
    words = text.split()
    return [
        " ".join(words[i:i+chunk_size])
        for i in range(0, len(words), chunk_size)
    ]

# Search relevant information
def search_information(question, chunks):
    embeddings = model.encode(chunks)
    question_embedding = model.encode([question])[0]

    similarities = np.dot(
        embeddings, question_embedding
    ) / (
        np.linalg.norm(embeddings, axis=1)
        * np.linalg.norm(question_embedding)
        + 1e-10
    )

    return chunks[int(np.argmax(similarities))]

# Generate summary
def generate_summary(text):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return " ".join(sentences[:5])

# Calculator
def calculator(expression):
    try:
        allowed = set("0123456789+-*/(). %")

        if not expression or not set(expression) <= allowed:
            return "Invalid expression"

        return eval(expression, {"__builtins__": {}}, {})
    except Exception:
        return "Invalid calculation"

# Website heading
st.title("📚 AI Study Assistant")

st.write(
    "Upload your study PDF and ask questions "
    "to find relevant information."
)

# PDF upload
uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file:

    text = extract_text(uploaded_file)

    if not text.strip():
        st.error("No readable text found in PDF.")
        st.stop()

    chunks = split_text(text)

    st.success("PDF uploaded successfully!")

    # Tabs
    tab1, tab2, tab3 = st.tabs([
        "💬 Chat with PDF",
        "📝 Summary",
        "🧮 Calculator"
    ])

    with tab1:

        st.subheader("Ask Questions")

        question = st.text_input(
            "Enter your question"
        )

        if st.button("Search Answer"):

            if question.strip():

                answer = search_information(
                    question, chunks
                )

                st.write("### Relevant Information")
                st.write(answer)

            else:
                st.warning("Enter a question.")

    with tab2:

        st.subheader("Study Notes Summary")

        if st.button("Generate Summary"):

            summary = generate_summary(text)

            st.write(summary)

    with tab3:

        st.subheader("Study Calculator")

        expression = st.text_input(
            "Enter calculation"
        )

        if st.button("Calculate"):

            st.write(
                "Result:",
                calculator(expression)
            )

else:

    st.info("Please upload a PDF to get started.")

st.caption("Developed using Python and Streamlit")
