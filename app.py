import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from self_rag.chains import build_llm
from self_rag.config import validate_environment
from self_rag.graph import build_self_rag_graph
from self_rag.ingestion import build_vector_store
from self_rag.state import make_initial_state

load_dotenv()

st.set_page_config(page_title="Self-RAG", page_icon="🧠", layout="wide")
st.title("Self-RAG")
st.caption("A self-reflective RAG pipeline with retrieval decisions, evidence verification, answer revision, and query rewriting.")

with st.sidebar:
    st.header("Pipeline configuration")
    st.write("**Vector store:** FAISS")
    st.write("**Embedding model:** Gemini Embedding")
    st.write("**LLM:** Groq")
    st.write("**Retrieved chunks:** 4")
    search_scope = st.radio(
        "Search scope",
        options=["pdf_only", "hybrid"],
        format_func=lambda value: "Uploaded PDF only" if value == "pdf_only" else "PDF + web search",
        help="Hybrid mode uses Tavily when the uploaded PDF does not contain relevant evidence.",
    )

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
question = st.text_area(
    "Ask a question",
    placeholder="Enter a question about the uploaded document...",
    height=100,
)
run = st.button(
    "Run Self-RAG",
    type="primary",
    disabled=uploaded_file is None or not question.strip(),
)

if run:
    pdf_path = None
    try:
        validate_environment(require_tavily=(search_scope == "hybrid"))

        with st.spinner("Loading the PDF and building the FAISS index..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temporary_file:
                temporary_file.write(uploaded_file.getvalue())
                pdf_path = temporary_file.name

            vector_store, page_count, chunk_count = build_vector_store(pdf_path)

        st.success(f"Indexed {page_count} pages into {chunk_count} chunks.")

        with st.spinner("Executing the Self-RAG graph..."):
            llm = build_llm()
            graph = build_self_rag_graph(
                retriever=vector_store.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 4},
                ),
                llm=llm,
            )
            result = graph.invoke(
                make_initial_state(question.strip(), search_scope=search_scope)
            )

        st.subheader("Answer")
        st.markdown(result.get("answer") or "No answer was generated.")

        first, second, third = st.columns(3)
        first.metric("Retrieval required", result.get("need_retrieval") or "N/A")
        second.metric("Evidence source", result.get("source") or "General knowledge")
        third.metric("Grounding verdict", result.get("issup") or "Not evaluated")

        st.write("**Answer usefulness:**", result.get("isuse", "N/A"))
        if result.get("use_reason"):
            st.caption(result["use_reason"])

        with st.expander("Retrieval details"):
            st.write("**Original question:**", result.get("question"))
            st.write("**Rewritten PDF query:**", result.get("rewrite_question") or "Not used")
            st.write("**Web search query:**", result.get("web_query") or "Not used")
            st.write("**Web search attempts:**", result.get("max_retrires_web_search", 0))
            st.write("**PDF retrieval results**")
            for index, document in enumerate(result.get("docs", []), start=1):
                st.markdown(f"**Chunk {index}**")
                st.write(document.page_content)
                st.caption(str(document.metadata))

        with st.expander("Evidence evaluation"):
            st.write("**Relevant documents**")
            for index, document in enumerate(result.get("relevant_docs", []), start=1):
                st.markdown(f"**Relevant chunk {index}**")
                st.write(document.page_content)

            st.write("**Rejected documents**")
            for index, document in enumerate(result.get("not_relevant_docs", []), start=1):
                st.markdown(f"**Rejected chunk {index}**")
                st.write(document.page_content)

            st.write("**Grounding evidence**")
            for evidence in result.get("evidence", []):
                st.write(f"- {evidence}")

        with st.expander("Web search results"):
            for index, document in enumerate(result.get("web_docs", []), start=1):
                st.markdown(f"**Result {index}**")
                st.write(document.page_content)

        with st.expander("Execution state"):
            st.json({
                "rewrite_tries": result.get("rewrite_tries", 0),
                "answer_revision_retries": result.get("retries", 0),
                "web_search_retries": result.get("max_retrires_web_search", 0),
                "search_scope": result.get("search_scope"),
            })

    except Exception as exc:
        st.error(f"Self-RAG execution failed: {exc}")
        st.exception(exc)
    finally:
        if pdf_path and os.path.exists(pdf_path):
            os.unlink(pdf_path)
else:
    st.info("Upload a PDF, enter a question, and run the Self-RAG workflow.")
