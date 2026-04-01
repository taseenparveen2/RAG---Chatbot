from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from dotenv import load_dotenv
import os

# Load env
load_dotenv()

# Load PDF
loader = PyPDFLoader("data//python_notes.pdf")
documents = loader.load()

# Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)
chunks = text_splitter.split_documents(documents)

# Embeddings
embedding = HuggingFaceEmbeddings()

# Vector store
vector_store = FAISS.from_documents(chunks, embedding)

# Retriever
retriever = vector_store.as_retriever()

# LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

# RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

# Query loop
while True:
    query = input("Ask: ")
    if query == "exit":
        break
    print(qa_chain.run(query))





