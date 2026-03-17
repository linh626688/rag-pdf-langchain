import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from rag.embedder import get_retriever
from rag.prompts import get_qa_prompt, get_contextualize_q_prompt

def get_conversational_chain():
    """
    Returns the Conversational QA chain combining LLM, retriever and memory components.
    """
    # Initialize LLM with Gemini
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0, max_tokens=500)
    
    # Get vectorstore retriever
    retriever = get_retriever()
    
    # Define prompt templates
    contextualize_q_prompt = get_contextualize_q_prompt()
    qa_prompt = get_qa_prompt()
    
    # Create History Aware Retriever: modifies question query using history
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )
    
    # Combine documents chain (Question answering)
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    # Final retrieval chain
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    
    return rag_chain

