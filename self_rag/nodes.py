from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.documents import Document

from self_rag.config import MAX_ANSWER_RETRIES, MAX_RETRIES_WEB_SEARCH, MAX_REWRITE_TRIES, TAVILY_MAX_RESULTS
from self_rag.state import SelfRAGState


def create_nodes(retriever, llm, chains):
    """Create graph nodes with runtime dependencies injected."""

    def decide_retrieval(state: SelfRAGState):
        result = chains["decide_retrieval"].invoke({"question": state["question"]})
        return {"need_retrieval": result.need_retrieval}

    def generate_answer(state: SelfRAGState):
        answer = chains["general_answer"].invoke({"question": state["question"]})
        return {"answer": answer}

    def retrieve(state: SelfRAGState):
        query = state.get("rewrite_question") or state["question"]
        return {
            "docs": retriever.invoke(query),
            "source": "PDF",
            "web_docs": [],
            "relevant_docs": [],
            "not_relevant_docs": [],
            "context": "",
        }

    def is_relevant(state: SelfRAGState):
        relevant_docs, not_relevant_docs = [], []
        candidates = (
            state.get("web_docs", [])
            if state.get("source") == "Tavily Web Search"
            else state.get("docs", [])
        )
        for document in candidates:
            result = chains["relevance"].invoke({
                "question": state["question"],
                "doc": document.page_content,
            })
            (relevant_docs if result.is_retrieval_relevant else not_relevant_docs).append(document)
        return {"relevant_docs": relevant_docs, "not_relevant_docs": not_relevant_docs}

    def generate_from_context(state: SelfRAGState):
        context = "\n\n".join(
            doc.page_content for doc in state.get("relevant_docs", [])
        )
        if not context:
            return {"answer": "No relevant Document found", "context": ""}
        answer = chains["answer"].invoke({
            "question": state["question"],
            "source": state.get("source", "Unknown"),
            "context": context,
        })
        return {"answer": answer, "context": context}

    def query_rewrite_node(state: SelfRAGState):
        result = chains["web_query"].invoke({"question": state["question"]})
        return {"web_query": result.query}

    def web_search(state: SelfRAGState):
        # Initialize Tavily only when the graph actually needs web search.
        tavily = TavilySearchResults(max_results=TAVILY_MAX_RESULTS)
        query = state.get("web_query") or state["question"]
        results = tavily.invoke({"query": query})
        web_docs = []
        for result in results or []:
            title = result.get("title", "")
            url = result.get("url", "")
            content = result.get("content", "") or result.get("snippet", "")
            web_docs.append(Document(
                page_content=f"TITLE: {title}\nURL: {url}\nCONTENT: {content}",
                metadata={"url": url, "title": title},
            ))
        return {
            "web_docs": web_docs,
            "source": "Tavily Web Search",
            "max_retrires_web_search": state.get("max_retrires_web_search", 0) + 1,
        }

    def is_sup(state: SelfRAGState):
        result = chains["grounding"].invoke({
            "source": state["source"],
            "question": state["question"],
            "context": state["context"],
            "answer": state["answer"],
        })
        return {"issup": result.verdict, "evidence": result.evidence}

    def revise_answer(state: SelfRAGState):
        answer = chains["revise"].invoke({
            "source": state["source"],
            "question": state["question"],
            "context": state["context"],
            "answer": state["answer"],
        })
        return {"answer": answer, "retries": state.get("retries", 0) + 1}

    def is_use(state: SelfRAGState):
        result = chains["usefulness"].invoke({
            "question": state["question"],
            "answer": state["answer"],
        })
        return {
            "isuse": "useful" if result.isuse else "not_useful",
            "use_reason": result.reason,
        }

    def no_answer_found(state: SelfRAGState):
        return {"answer": "No relevant Answer Found!"}

    def rewrite_question(state: SelfRAGState):
        messages = chains["rewrite_question"].format_messages(
            question=state["question"],
            search_query=state.get("rewrite_question") or state["question"],
            context=state.get("context", ""),
        )
        response = llm.invoke(messages)
        return {
            "rewrite_question": response.content.strip(),
            "rewrite_tries": state.get("rewrite_tries", 0) + 1,
        }

    return {
        "decide_retrieval": decide_retrieval,
        "generate_answer": generate_answer,
        "retrieve": retrieve,
        "is_relevant": is_relevant,
        "generate_from_context": generate_from_context,
        "query_rewrite_node": query_rewrite_node,
        "web_search": web_search,
        "is_sup": is_sup,
        "revise_answer": revise_answer,
        "is_use": is_use,
        "no_answer_found": no_answer_found,
        "rewrite_question": rewrite_question,
    }


def route_decide_retrieval(state: SelfRAGState) -> str:
    return "generate_answer" if state["need_retrieval"] == "no" else "retrieve"


def route_after_relevance(state: SelfRAGState) -> str:
    if state.get("relevant_docs"):
        return "generate_from_context"
    if state.get("search_scope") == "pdf_only":
        return "no_answer_found"
    if state.get("max_retrires_web_search", 0) >= MAX_RETRIES_WEB_SEARCH:
        return "no_answer_found"
    return "query_rewrite_node"


def route_is_sup(state: SelfRAGState) -> str:
    if state["issup"] == "fully_supported":
        return "is_use"
    if state.get("retries", 0) >= MAX_ANSWER_RETRIES:
        return "is_use"
    return "revise_answer"


def route_is_use(state: SelfRAGState) -> str:
    if state["isuse"] == "useful":
        return "END"
    if state.get("rewrite_tries", 0) >= MAX_REWRITE_TRIES:
        return "no_answer_found"
    return "rewrite_question"
