import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(
    page_title="C++ Chatbot",
    page_icon="💻",
    layout="wide"
)

st.title("💻 C++ RAG Chatbot")
st.write("Ask anything about C++ programming.")

# Cache the vector database
@st.cache_resource
def load_vector_db():
    loader = TextLoader("cppTextData.txt", encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=20
    )

    docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(docs, embeddings)

    return db

db = load_vector_db()

query = st.text_input(
    "Ask your C++ question",
    placeholder="Example: What is a pointer?"
)

if st.button("Search"):

    if query.strip() == "":
        st.warning("Please enter a question.")
    else:
        results = db.similarity_search(query, k=3)

        st.subheader("Answer")

        if len(results) == 0:
            st.error("No relevant information found.")
        else:
            for i, doc in enumerate(results, 1):
                st.markdown(f"### Result {i}")
                st.write(doc.page_content)
                st.divider()