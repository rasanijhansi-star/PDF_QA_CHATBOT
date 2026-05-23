# src/pdf_loader.py

from langchain_community.document_loaders import PyPDFLoader
import tempfile


def load_pdf(uploaded_files):
    """
    Takes a PDF file uploaded from Streamlit,
    saves it temporarily, loads it using LangChain,
    and returns the documents.
    """

    # Save uploaded file to a temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_files.read())
        temp_path = temp_file.name

    # Load PDF using LangChain
    loader = PyPDFLoader(temp_path)
    documents = loader.load()

    return documents