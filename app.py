import streamlit as st
import os
from dotenv import load_dotenv

from rag.loader import load_and_split_pdf
from rag.embedder import get_vectorstore
from rag.chain import get_conversational_chain
from utils.helpers import get_sources_citation
from langchain_core.messages import HumanMessage, AIMessage

# Load environment variables
load_dotenv()

# Basic App Configuration
st.set_page_config(page_title="DocChat - PDF Chatbot", page_icon="📄")
st.title("📄 DocChat - Chat with your PDF")

# Initialize Chat History if not present
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

# Sidebar for PDF upload
with st.sidebar:
    st.header("1. Upload PDF")
    uploaded_file = st.file_uploader("Upload your document", type=["pdf"])
    
    if uploaded_file and not st.session_state.pdf_processed:
        if st.button("Process Document"):
            with st.spinner("Processing your PDF..."):
                try:
                    # 1. Load and split
                    chunks = load_and_split_pdf(uploaded_file)
                    st.info(f"Loaded {len(chunks)} text chunks.")
                    
                    # 2. Embed and initialize vector db
                    get_vectorstore(documents=chunks)
                    
                    st.session_state.pdf_processed = True
                    st.success("Document processed and saved to database!")
                except Exception as e:
                    st.error(f"Error processing PDF: {e}")

    st.markdown("---")
    st.markdown("""
        **About**
        
        A simple RAG-based Chatbot built with LangChain, OpenAI API, Streamlit, and ChromaDB.
    """)

# Main UI for Chatting
if not st.session_state.pdf_processed:
    st.info("Please upload and process a PDF document in the sidebar to start chatting.")
else:
    # Render previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat Input
    user_query = st.chat_input("Ask a question about the document...")
    
    if user_query:
        # Display user message
        with st.chat_message("user"):
            st.markdown(user_query)
        st.session_state.messages.append({"role": "user", "content": user_query})

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                chain = get_conversational_chain()
                
                # We limit history to 5 turns to save context length
                history_for_chain = st.session_state.chat_history[-5:]
                
                response = chain.invoke({
                    "input": user_query,
                    "chat_history": history_for_chain
                })
                
                answer = response.get("answer", "")
                sources = response.get("context", [])
                
                # Format final text with citations
                citation_text = get_sources_citation(sources)
                final_response = answer + "\n" + citation_text
                
                st.markdown(final_response)
                
        # Save assistant msg
        st.session_state.messages.append({"role": "assistant", "content": final_response})
        
        # Append to conversational memory objects
        st.session_state.chat_history.extend([
            HumanMessage(content=user_query),
            AIMessage(content=answer)
        ])
