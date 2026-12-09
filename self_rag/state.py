from typing import List, Literal, TypedDict

from langchain_core.documents import Document


class SelfRAGState(TypedDict):
    question: str
    docs: List[Document]
    answer: str

    need_retrieval: str
    max_retrires_web_search: int

    relevant_docs: List[Document]
    not_relevant_docs: List[Document]

    search_scope: Literal["pdf_only", "hybrid"]
    web_query: str
    web_docs: List[Document]

    context: str
    source: str

    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str]
    retries: int

    isuse: Literal["useful", "not_useful"]
    use_reason: str

    rewrite_question: str
    rewrite_tries: int


def make_initial_state(
    question: str,
    search_scope: Literal["pdf_only", "hybrid"] = "hybrid",
) -> SelfRAGState:
    """Create a complete, predictable initial LangGraph state."""
    return {
        "question": question,
        "docs": [],
        "answer": "",
        "need_retrieval": "",
        "max_retrires_web_search": 0,
        "relevant_docs": [],
        "not_relevant_docs": [],
        "search_scope": search_scope,
        "web_query": "",
        "web_docs": [],
        "context": "",
        "source": "",
        "issup": "fully_supported",
        "evidence": [],
        "retries": 0,
        "isuse": "useful",
        "use_reason": "",
        "rewrite_question": "",
        "rewrite_tries": 0,
    }
