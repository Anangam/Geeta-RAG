import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from utils import load_vector_store, get_llm

st.set_page_config(page_title="Bhagavad Gita RAG", page_icon="🕉️")

st.title("🕉️ Bhagavad Gita Chatbot")
st.markdown("Ask questions and get answers derived directly from the teachings of the Bhagavad Gita.")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Load dependencies once
@st.cache_resource
def initialize_rag():
    vector_store = load_vector_store()
    if vector_store is None:
        return None, False
    
    try:
        llm = get_llm()
    except Exception as e:
        st.error(f"Error loading LLM: {e}")
        return None, False
        
    # Retrieve top 4 chunks
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    
    system_prompt = (
        "You are a helpful and respectful assistant answering questions based on the Bhagavad Gita. "
        "Answer the user's question using ONLY the provided context. "
        "Adopt a respectful tone (e.g., 'According to the Bhagavad Gita...'), but do NOT claim to literally be Lord Krishna. "
        "If the answer is not available in the context, you MUST respond exactly with: "
        "'I could not find an answer to this question in the Bhagavad Gita.' "
        "\n\nContext:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
        
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain, True

rag_chain, is_initialized = initialize_rag()

if not is_initialized:
    st.warning("Vector store not found or missing credentials! Please check that `GOOGLE_API_KEY` is in `.env` and you have run `python create_vector_store.py` after placing the PDF.")
    st.stop()

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if user_query := st.chat_input("Ask a question about the Bhagavad Gita..."):
    # Append user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)
        
    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Reflecting on the teachings..."):
            try:
                answer = rag_chain.invoke(user_query)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"An error occurred: {e}")
