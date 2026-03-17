import os
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

CHROMA_PERSIST_DIR = "chroma_db"

def get_vectorstore(documents=None):
    """
    Initializes ChromaDB with GoogleGenerativeAIEmbeddings.
    If 'documents' are passed, we add them to the vectorstore.
    Otherwise, we initialize it using the existing persistent directory if it exists.
    """
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    if documents:
        # Create a new index from documents or add to existing DB
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=CHROMA_PERSIST_DIR
        )
    else:
        # Load existing index
        vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embeddings
        )
        
    return vectorstore

def get_retriever():
    """
    Returns the retriever instance from the vectorstore for the query pipeline.
    """
    vectorstore = get_vectorstore()
    # Configuration matches the k=4 detail in PRD
    return vectorstore.as_retriever(search_kwargs={"k": 4})
