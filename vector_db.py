# vector_db.py
"""Handles vector store creation and management."""

import streamlit as st
import os # Import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
# Remove RecursiveCharacterTextSplitter if no longer needed here

# --- Configuration ---
INDEX_LOAD_PATH = "faiss_index" # Folder where the index is saved
# --- End Configuration ---

@st.cache_resource # Still cache the loading process
def get_vectorstore(api_key: str): # Removed kb_text argument
    """Loads the pre-built FAISS index from local storage."""
    if not api_key:
        st.error("Google API Key not found. Please configure Streamlit Secrets.")
        st.stop()

    # Check if the index path exists
    if not os.path.exists(INDEX_LOAD_PATH):
        st.error(f"FAISS index folder not found at '{INDEX_LOAD_PATH}'.")
        st.info("Please run the 'build_index.py' script first to create the index.")
        st.stop()

    print(f"Loading FAISS index from: '{INDEX_LOAD_PATH}'") # Add print statement
    try:
        # Initialize the embedding model (needed to load the index)
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001", google_api_key=api_key
        )

        # Load the FAISS index from the specified folder
        vectorstore = FAISS.load_local(
            INDEX_LOAD_PATH,
            embeddings,
            # Add this line if you encounter deserialization issues,
            # especially when moving between environments/machines.
            # Use with caution if security is paramount.
            allow_dangerous_deserialization=True
        )
        print("FAISS index loaded successfully.") # Add print statement
        return vectorstore
    except Exception as e:
        st.error(f"Error loading FAISS index: {e}")
        st.stop()