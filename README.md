# Bhagavad Gita RAG Application

A lightweight Retrieval-Augmented Generation (RAG) application using the Bhagavad Gita as the knowledge base.

## Features
- **Frontend**: Streamlit
- **LLM**: Google Gemini (Flash model)
- **Vector Database**: FAISS (local)
- **Embeddings**: Hugging Face (`sentence-transformers/all-MiniLM-L6-v2`)

## Setup Instructions

1. **Create and Activate Virtual Environment**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Environment Setup**
   - Ensure your existing `.env` file in the root directory contains your Gemini API key:
     ```
     GOOGLE_API_KEY=your_api_key_here
     ```

4. **Prepare Data**
   - Place your `bhagavad_gita.pdf` file inside the `data/` folder.

5. **Create the Vector Store**
   - Run the script to parse the PDF and create the local FAISS vector store.
   ```bash
   python create_vector_store.py
   ```

6. **Run the Application**
   ```bash
   streamlit run app.py
   ```
