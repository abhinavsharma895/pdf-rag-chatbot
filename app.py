import uuid
import hashlib
import streamlit as st

from dotenv import load_dotenv

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from u1.ingestion_pipeline import load_all_sources
from u1.hybrid_engine import HybridSearchEngine


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="RAG-CHATBOT",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG-CHATBOT")
st.caption(
    "Chat with PDFs, Word documents and website pages "
    "using Hybrid RAG."
)


# ==========================================
# MODELS
# ==========================================

@st.cache_resource
def get_models():

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview"
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.2,
        max_retries=2
    )

    return embeddings, model


embeddings, model = get_models()


# ==========================================
# TEXT CHUNKING
# ==========================================

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    return splitter.split_documents(documents)


# ==========================================
# CREATE VECTOR STORE
# ==========================================

def create_vector_store(chunks, embedding_model):

    vector_store = Chroma(
        collection_name=f"documind_{uuid.uuid4().hex}",
        embedding_function=embedding_model
    )

    vector_store.add_documents(chunks)

    return vector_store


# ==========================================
# CONTEXT FORMATTING
# ==========================================

SYSTEM_PROMPT = """
You are DocuMind, an intelligent document assistant.

Rules:
1. Answer using only the supplied context.
2. Never invent facts.
3. Cite sources using [SOURCE 1], [SOURCE 2], etc.
4. Use page numbers for PDFs.
5. Use paragraph numbers for DOCX files.
6. Use the webpage title and URL for webpages.
7. If information is unavailable, say:
   "I could not find this information in the selected documents."

Context:
{context}
"""


def format_context(docs):

    parts = []

    for i, doc in enumerate(docs, start=1):

        metadata = doc.metadata

        source = metadata.get("source", "Unknown source")
        file_type = metadata.get("file_type", "document")

        location = ""

        if file_type == "pdf":
            location = f"Page: {metadata.get('page', 'Unknown')}"

        elif file_type == "docx":
            location = (
                f"Paragraph: {metadata.get('paragraph', 'Unknown')}"
            )

        elif file_type == "webpage":
            location = (
                f"Title: {metadata.get('title', 'Untitled webpage')}"
            )

        parts.append(
            f"""
[SOURCE {i}]
Source: {source}
Type: {file_type}
{location}

Content:
{doc.page_content}
"""
        )

    return "\n\n".join(parts)


# ==========================================
# GENERATE ANSWER
# ==========================================

def ask_model(question, docs, history):

    context = format_context(docs)

    messages = [
        SystemMessage(
            content=SYSTEM_PROMPT.format(context=context)
        )
    ]

    for message in history:

        if message["role"] == "user":
            messages.append(
                HumanMessage(content=message["content"])
            )

        elif message["role"] == "assistant":
            messages.append(
                AIMessage(content=message["content"])
            )

    messages.append(HumanMessage(content=question))

    response = model.invoke(messages)

    if isinstance(response.content, str):
        return response.content

    return "\n".join(
        block["text"]
        for block in response.content
        if isinstance(block, dict) and block.get("type") == "text"
    )


# ==========================================
# SOURCE DISPLAY
# ==========================================

def build_sources(docs):

    sources = []

    for i, doc in enumerate(docs, start=1):

        metadata = doc.metadata

        sources.append({
            "id": i,
            "source": metadata.get("source", "Unknown"),
            "file_type": metadata.get("file_type", "document"),
            "page": metadata.get("page"),
            "paragraph": metadata.get("paragraph"),
            "title": metadata.get("title"),
            "text": doc.page_content
        })

    return sources


def show_sources(sources):

    with st.expander(f"📚 Sources ({len(sources)})"):

        for source in sources:

            st.markdown(
                f"**[SOURCE {source['id']}] {source['source']}**"
            )

            if source["file_type"] == "pdf":
                st.caption(f"Page: {source['page']}")

            elif source["file_type"] == "docx":
                st.caption(
                    f"Paragraph: {source['paragraph']}"
                )

            elif source["file_type"] == "webpage":
                st.caption(
                    f"Webpage: {source['title']}"
                )

            st.write(source["text"][:500])


# ==========================================
# SIDEBAR - DOCUMENT INPUT
# ==========================================

st.sidebar.title("📂")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or DOCX files",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

st.sidebar.divider()

st.sidebar.subheader("🌐 Add Website")

website_url = st.sidebar.text_input(
    "Website URL",
    placeholder="https://example.com"
)

add_url = st.sidebar.button(
    "Add Website",
    use_container_width=True
)

# Maintain URL list
if "website_urls" not in st.session_state:
    st.session_state.website_urls = []

if add_url:

    if website_url.strip():

        if website_url.strip() not in st.session_state.website_urls:
            st.session_state.website_urls.append(
                website_url.strip()
            )

        st.rerun()

    else:
        st.sidebar.warning("Please enter a URL.")


# ==========================================
# INGESTION AND INDEXING
# ==========================================

if "index_key" not in st.session_state:
    st.session_state.index_key = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "hybrid_engine" not in st.session_state:
    st.session_state.hybrid_engine = None

if "all_chunks" not in st.session_state:
    st.session_state.all_chunks = []


file_signature = []

for file in uploaded_files or []:

    file_bytes = file.getvalue()

    file_signature.append(
        (
            file.name,
            hashlib.sha256(file_bytes).hexdigest()
        )
    )

current_key = hashlib.sha256(
    repr(
        (
            file_signature,
            sorted(st.session_state.website_urls)
        )
    ).encode()
).hexdigest()


if not uploaded_files and not st.session_state.website_urls:

    st.info(
        "Upload a PDF or DOCX, or add a website URL "
        "from the sidebar to get started."
    )

else:

    if st.session_state.index_key != current_key:

        with st.spinner("Loading and indexing documents..."):

            try:

                documents = load_all_sources(
                    uploaded_files=uploaded_files,
                    urls=st.session_state.website_urls
                )

                if not documents:
                    st.error("No readable document content found.")
                    st.stop()

                chunks = split_documents(documents)

                if not chunks:
                    st.error("No text chunks were generated.")
                    st.stop()

                vector_store = create_vector_store(
                    chunks,
                    embeddings
                )

                hybrid_engine = HybridSearchEngine(
                    chunks=chunks,
                    vector_store=vector_store,
                    top_k=4
                )

                st.session_state.all_chunks = chunks
                st.session_state.vector_store = vector_store
                st.session_state.hybrid_engine = hybrid_engine
                st.session_state.index_key = current_key

                # New knowledge base = reset conversation
                st.session_state.messages = []

                st.success("Documents indexed successfully!")

            except Exception as error:

                st.error(f"Indexing failed: {error}")
                st.stop()


# ==========================================
# DOCUMENT FILTER
# ==========================================

if st.session_state.hybrid_engine:

    source_names = sorted({
        doc.metadata.get("source", "Unknown")
        for doc in st.session_state.all_chunks
    })

    selected_file = st.sidebar.selectbox(
        "📚 Search documents",
        ["All Documents"] + source_names
    )

    st.sidebar.divider()

    st.sidebar.metric(
        "Total chunks",
        len(st.session_state.all_chunks)
    )

    st.sidebar.metric(
        "Total sources",
        len(source_names)
    )


    # ======================================
    # CHAT HISTORY
    # ======================================

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):
                show_sources(message["sources"])


    # ======================================
    # USER QUESTION
    # ======================================

    question = st.chat_input(
        "Ask anything about your documents..."
    )

    if question:

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Running hybrid search..."):

                docs = st.session_state.hybrid_engine.search(
                    question=question,
                    selected_file=selected_file
                )

                if docs:

                    answer = ask_model(
                        question,
                        docs,
                        st.session_state.messages
                    )

                    sources = build_sources(docs)

                else:

                    answer = (
                        "I could not find this information "
                        "in the selected documents."
                    )

                    sources = []

            st.markdown(answer)

            if sources:
                show_sources(sources)

        # Save conversation
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })
