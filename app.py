import os
import tempfile
from dotenv import load_dotenv

import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI

# =========================
# LOAD ENV VARIABLES
# =========================
load_dotenv()

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Mistral RAG Chat",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Mistral RAG Chat Application")
st.markdown("Upload PDFs or add your own text content and ask questions.")

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.header("⚙️ Settings")

    chunk_size = st.slider("Chunk Size", 200, 2000, 1000)
    chunk_overlap = st.slider("Chunk Overlap", 0, 500, 200)

    st.markdown("---")

    st.subheader("📄 Upload PDF Files")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    st.markdown("---")

    st.subheader("📝 Add Custom Text")
    custom_text = st.text_area(
        "Paste your content here",
        height=200,
        placeholder="Enter notes, documentation, articles, etc..."
    )

    process_btn = st.button("🚀 Process Documents")

# =========================
# SESSION STATE
# =========================
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# =========================
# EMBEDDING + LLM
# =========================
embedding_model = MistralAIEmbeddings()

llm = ChatMistralAI(
    model="mistral-small-2506",
    temperature=0.2
)

# =========================
# PROMPT TEMPLATE
# =========================
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a helpful assistant for answering questions based on retrieved documents.

            Rules:
            - Use the provided context only.
            - If the answer is not in the context, say you don't know.
            - Give detailed and accurate answers.
            - Always use all relevant retrieved documents.
            """
        ),
        (
            "human",
            """
            Context:
            {context}

            Question:
            {question}
            """
        )
    ]
)

# =========================
# DOCUMENT PROCESSING
# =========================
def process_documents(uploaded_files, custom_text):
    documents = []

    # Process PDFs
    if uploaded_files:
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                temp_path = tmp_file.name

            loader = PyPDFLoader(temp_path)
            pdf_docs = loader.load()
            documents.extend(pdf_docs)

            os.remove(temp_path)

    # Process custom text
    if custom_text.strip():
        text_doc = Document(page_content=custom_text)
        documents.append(text_doc)

    return documents

# =========================
# CREATE VECTORSTORE
# =========================
def create_vectorstore(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    split_docs = splitter.split_documents(documents)

    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embedding_model,
        persist_directory="chroma_db"
    )

    return vectorstore

# =========================
# PROCESS BUTTON
# =========================
if process_btn:
    if not uploaded_files and not custom_text.strip():
        st.warning("Please upload a PDF or add text content.")

    else:
        with st.spinner("Processing documents..."):
            docs = process_documents(uploaded_files, custom_text)
            vectorstore = create_vectorstore(docs)

            st.session_state.vectorstore = vectorstore

        st.success("Documents processed successfully!")

# =========================
# CHAT SECTION
# =========================
st.markdown("---")
st.header("Ask Questions")

query = st.chat_input("Ask a question about your documents...")

# Display chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# =========================
# HANDLE QUERY
# =========================
if query:
    if st.session_state.vectorstore is None:
        st.warning("Please upload and process documents first.")

    else:
        # Add user message
        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": query
            }
        )

        with st.chat_message("user"):
            st.markdown(query)

        # Create retriever
        retriever = st.session_state.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,
                "fetch_k": 10,
                "lambda_mult": 0.5
            }
        )

        with st.spinner("Thinking..."):
            retrieved_docs = retriever.invoke(query)

            context = "\n\n".join(
                [doc.page_content for doc in retrieved_docs]
            )

            final_prompt = prompt.format_prompt(
                context=context,
                question=query
            )

            answer = llm.invoke(final_prompt.to_messages())

            response = answer.content

        # Display assistant response
        with st.chat_message("assistant"):
            st.markdown(response)

            # Expandable retrieved docs
            with st.expander("📚 Retrieved Context"):
                for i, doc in enumerate(retrieved_docs, start=1):
                    st.markdown(f"### Document Chunk {i}")
                    st.write(doc.page_content)
                    st.markdown("---")

        # Save assistant response
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": response
            }
        )

