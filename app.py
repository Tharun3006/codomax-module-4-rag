
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.title("Chat With Your Documents")

st.write("Ask questions based on your document!")

# Load document
with open("sample_document.txt", "r") as file:
    document = file.read()

# Split document
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30
)

chunks = splitter.split_text(document)

# Load embedding model
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# Create vector database
@st.cache_resource
def create_database():
    client = chromadb.Client()
    collection = client.create_collection(
        name="rag_chatbot"
    )

    embeddings = model.encode(chunks)

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings.tolist()
    )

    return collection

collection = create_database()

# Question input
question = st.text_input("Ask your question:")

if question:

    question_embedding = model.encode([question])

    results = collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=2
    )

    st.subheader("Retrieved Information")

    for result in results["documents"][0]:
        st.write(result)
