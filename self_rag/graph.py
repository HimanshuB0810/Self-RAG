from langgraph.graph import END, START, StateGraph

from self_rag.chains import build_chains
from self_rag.nodes import create_nodes, route_after_relevance, route_decide_retrieval, route_is_sup, route_is_use
from self_rag.state import SelfRAGState


def build_self_rag_graph(retriever, llm):
    """Construct and compile the Self-RAG LangGraph."""
    chains = build_chains(llm)
    nodes = create_nodes(retriever, llm, chains)
    graph = StateGraph(SelfRAGState)

    for name, node in nodes.items():
        graph.add_node(name, node)

    graph.add_edge(START, "decide_retrieval")
    graph.add_conditional_edges("decide_retrieval", route_decide_retrieval, {
        "generate_answer": "generate_answer",
        "retrieve": "retrieve",
    })
    graph.add_edge("generate_answer", END)
    graph.add_edge("retrieve", "is_relevant")
    graph.add_conditional_edges("is_relevant", route_after_relevance, {
        "generate_from_context": "generate_from_context",
        "query_rewrite_node": "query_rewrite_node",
        "no_answer_found": "no_answer_found",
    })
    graph.add_edge("query_rewrite_node", "web_search")
    graph.add_edge("web_search", "is_relevant")
    graph.add_edge("generate_from_context", "is_sup")
    graph.add_conditional_edges("is_sup", route_is_sup, {
        "is_use": "is_use",
        "revise_answer": "revise_answer",
    })
    graph.add_edge("revise_answer", "is_sup")
    graph.add_conditional_edges("is_use", route_is_use, {
        "END": END,
        "no_answer_found": "no_answer_found",
        "rewrite_question": "rewrite_question",
    })
    graph.add_edge("rewrite_question", "retrieve")
    graph.add_edge("no_answer_found", END)
    return graph.compile()
