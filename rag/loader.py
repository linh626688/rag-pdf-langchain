import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_split_pdf(uploaded_file):
    """
    Saves the uploaded file to a temporary location, loads it using PyPDFLoader,
    and chunks the text using RecursiveCharacterTextSplitter.
    Returns a list of chunked Document objects.
    """
    # Streamlit UploadedFile is not a path, it's a file-like object.
    # We need to save it temporarily to disk for PyPDFLoader to read.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_file_path)
        docs = loader.load()
        
        # Initialize text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        
        # Split documents
        splits = text_splitter.split_documents(docs)
        return splits
        
    finally:
        # Cleanup temp file
        if os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)
