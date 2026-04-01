import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from dotenv import load_dotenv
import os

# -----------------------------
# Load ENV
# -----------------------------
load_dotenv()

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("📄 RAG Chatbot with Groq")

# -----------------------------
# Load & Process PDF (cache)
# -----------------------------
@st.cache_resource
def load_data():
    loader = PyPDFLoader("data//python_notes.pdf")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,   # improved
        chunk_overlap=20
    )
    chunks = text_splitter.split_documents(documents)

    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(chunks, embedding)
    return vector_store

vector_store = load_data()
retriever = vector_store.as_retriever()

# -----------------------------
# LLM (Groq)
# -----------------------------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

# -----------------------------
# RAG Chain
# -----------------------------
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

# -----------------------------
# User Input
# -----------------------------
query = st.text_input("Ask something about the PDF:")

if query:
    with st.spinner("Thinking..."):
        try:
            response = qa_chain.run(query)
            st.success("Answer:")
            st.write(response)
        except Exception as e:
            st.error(f"Error: {str(e)}")