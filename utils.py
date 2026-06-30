import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

# Load environment variables (like GOOGLE_API_KEY)
load_dotenv()

# Constants
VECTOR_STORE_DIR = "vectorstore"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL_NAME = "gemini-2.5-flash" # Upgraded to available model

def get_embeddings():
    """Returns the Hugging Face embeddings model."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

def get_llm():
    """Returns the Gemini language model."""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("googleapi")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY (or googleapi) not found in .env file.")
    
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL_NAME, 
        temperature=0.3,
        google_api_key=api_key
    )

def load_vector_store():
    """Loads the existing FAISS vector store."""
    if not os.path.exists(VECTOR_STORE_DIR) or not os.listdir(VECTOR_STORE_DIR):
        return None
    
    # Check for faiss files
    if not any(f.endswith('.faiss') for f in os.listdir(VECTOR_STORE_DIR)):
        return None
        
    embeddings = get_embeddings()
    return FAISS.load_local(VECTOR_STORE_DIR, embeddings, allow_dangerous_deserialization=True)
