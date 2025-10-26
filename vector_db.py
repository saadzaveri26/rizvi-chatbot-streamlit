# vector_db.py
import streamlit as st
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

@st.cache_resource
def get_vectorstore(api_key: str, kb_text: str): # Takes 2 arguments
    """Creates and caches the vector store."""
    if not kb_text or kb_text.strip() == "":
        st.error("Knowledge base text is empty!")
        st.stop()
    if not api_key:
        st.error("Google API Key not found. Please configure Streamlit Secrets.")
        st.stop()
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=200
        )
        chunks = text_splitter.create_documents([kb_text])

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001", google_api_key=api_key
        )

        vectorstore = FAISS.from_documents(chunks, embeddings)
        print("Vector store created/loaded.") # Add a print statement
        return vectorstore
    except Exception as e:
        st.error(f"Error initializing vector store: {e}")
        st.stop()