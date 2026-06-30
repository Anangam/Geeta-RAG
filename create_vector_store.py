import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from utils import get_embeddings, VECTOR_STORE_DIR

PDF_PATH = os.path.join("data", "bhagavad_gita.pdf")

def create_store():
    print("Initializing vector store creation...")
    
    if os.path.exists(VECTOR_STORE_DIR) and os.listdir(VECTOR_STORE_DIR) and any(f.endswith('.faiss') for f in os.listdir(VECTOR_STORE_DIR)):
        print(f"Vector store already exists at '{VECTOR_STORE_DIR}'. Skipping creation.")
        return

    if not os.path.exists(PDF_PATH):
        print(f"Error: PDF file not found at {PDF_PATH}. Please place the PDF there.")
        return

    # Load PDF
    print("Loading PDF...")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()

    # Split text
    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(docs)
    
    print(f"Created {len(chunks)} chunks. Generating embeddings and saving to FAISS...")
    
    # Create and save vector store
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(VECTOR_STORE_DIR)
    
    print("Vector store created successfully!")

if __name__ == "__main__":
    create_store()
