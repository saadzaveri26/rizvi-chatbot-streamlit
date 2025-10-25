# build_index.py
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import knowledge_base # Import your knowledge base text
from dotenv import load_dotenv # To load API key from a .env file

# --- Configuration ---
INDEX_SAVE_PATH = "faiss_index" # Folder where the index will be saved
CHUNK_SIZE = 700
CHUNK_OVERLAP = 200
# --- End Configuration ---

def main():
    """Builds and saves the FAISS index."""
    print("Loading environment variables...")
    load_dotenv() # Load variables from a .env file in the same directory
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        print("❌ Error: GOOGLE_API_KEY not found in environment variables.")
        print("Please create a .env file in this directory with GOOGLE_API_KEY=YOUR_KEY")
        return

    if not knowledge_base or knowledge_base.strip() == "":
        print("❌ Error: Knowledge base text is empty in config.py.")
        return

    print("Splitting knowledge base text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = text_splitter.create_documents([knowledge_base])
    print(f"Created {len(chunks)} text chunks.")

    print("Initializing embedding model...")
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001", google_api_key=api_key
        )
    except Exception as e:
        print(f"❌ Error initializing embedding model: {e}")
        return

    print("Creating FAISS index from documents (this may take a while)...")
    try:
        vectorstore = FAISS.from_documents(chunks, embeddings)
        print("FAISS index created successfully.")
    except Exception as e:
        print(f"❌ Error creating FAISS index: {e}")
        return

    print(f"Saving FAISS index to folder: '{INDEX_SAVE_PATH}'")
    try:
        vectorstore.save_local(INDEX_SAVE_PATH)
        print("✅ FAISS index saved successfully!")
    except Exception as e:
        print(f"❌ Error saving FAISS index: {e}")

if __name__ == "__main__":
    # You might need to install python-dotenv: pip install python-dotenv
    main()