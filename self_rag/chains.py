from typing import List, Literal

from pydantic import BaseModel, Field
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from self_rag.config import LLM_MODEL


class DecideRetrieval(BaseModel):
    need_retrieval: Literal["yes", "no"] = Field(
        description="Whether retrieval is required to answer the question."
    )


class IsRelevant(BaseModel):
    is_retrieval_relevant: bool = Field(
        description="True when the document contains useful evidence for the question."
    )


class WebQuery(BaseModel):
    query: str = Field(description="Concise query optimized for web search.")


class IsSUPDecision(BaseModel):
    verdict: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str] = Field(default_factory=list)


class IsUSEDecision(BaseModel):
    isuse: bool = Field(
        description="Whether the answer is useful and directly addresses the question."
    )
    reason: str = Field(description="Short reason in one line.")


def build_llm():
    return ChatGroq(model=LLM_MODEL, temperature=0)


def build_chains(llm):
    """Build the structured-output and text-generation chains used by the graph."""
    decide_retrieval_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Decide whether the question can be answered using the LLM's "
            "parametric knowledge or requires retrieval. Return need_retrieval "
            "as 'no' for general questions and 'yes' when specific source "
            "information is required. Return valid JSON.",
        ),
        ("human", "Question: {question}"),
    ])
    decide_retrieval_chain = (
        decide_retrieval_prompt
        | llm.with_structured_output(DecideRetrieval, method="json_mode")
    )

    general_answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer using your own parametric knowledge. If unsure or if the "
            "answer requires specific sources, say: "
            "'I don't know based on my General Knowledge.'",
        ),
        ("human", "Question: {question}"),
    ])
    general_answer_chain = general_answer_prompt | llm | StrOutputParser()

    relevance_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are an evidence quality evaluator.

Return TRUE only when the document contains an actual explanation,
definition, factual statement, or evidence that helps answer the question.
The information must be sufficiently informative, not merely a topic mention.

Return FALSE when the document is only an index, table of contents, title,
keyword list, related but insufficient material, or irrelevant content.

Do not confuse keyword matching with answerability.
Return valid JSON with exactly one field: is_retrieval_relevant.
""",
        ),
        ("human", "Question: {question}\n\nDocument: {doc}"),
    ])
    relevance_chain = (
        relevance_prompt
        | llm.with_structured_output(IsRelevant, method="json_mode")
    )

    answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are an evidence-grounded AI assistant.

Answer the question using the retrieved evidence.

SOURCE RULES:
- If source is PDF, answer only using the uploaded PDF and say the answer
  is based on the PDF.
- If source is Tavily Web Search, state that the uploaded PDF did not
  provide sufficient evidence and that a Tavily web search was performed.
- For web results, synthesize all useful documents, prefer actual factual
  evidence, ignore indexes and unrelated content, and include source titles
  and URLs.
- Do not invent facts or URLs.
- If evidence is insufficient, explicitly say so.
- Never confuse a web-retrieved PDF with the user's uploaded PDF.

Answer directly rather than merely describing the documents.
""",
        ),
        (
            "human",
            "Question: {question}\n\nEvidence Source: {source}"
            "\n\nRetrieved Documents:\n{context}"
            "\n\nProvide a direct, evidence-supported answer.",
        ),
    ])
    answer_chain = answer_prompt | llm | StrOutputParser()

    web_query_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Rewrite the question into a short web search query of 6-15 words. "
            "If recency is implied (latest, recent, last week/month), include "
            "a constraint such as '(last 30 days)'. Do not answer the question. "
            "Return JSON with a single key: query.",
        ),
        ("human", "Question: {question}"),
    ])
    web_query_chain = (
        web_query_prompt
        | llm.with_structured_output(WebQuery, method="json_mode")
    )

    grounding_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are an evidence verification evaluator. Evaluate the generated answer
against the provided context only, regardless of whether the source is an
uploaded PDF or Tavily Web Search.

Classify as:
- fully_supported: all meaningful factual claims are supported.
- partially_supported: some claims are supported, others are not.
- no_support: the main claims are not supported.

Accept paraphrasing and synthesis across documents. Do not use parametric
knowledge, require exact word matching, or invent evidence.
Return up to five short evidence excerpts.
Return valid JSON with verdict and evidence.
""",
        ),
        (
            "human",
            "Evidence Source: {source}\nQuestion: {question}"
            "\nRetrieved Context:\n{context}"
            "\nGenerated Answer:\n{answer}\nEvaluate the answer.",
        ),
    ])
    grounding_chain = (
        grounding_prompt
        | llm.with_structured_output(IsSUPDecision, method="json_mode")
    )

    revise_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are a strict self-reflective answer reviser.
Use only the supplied context. Remove unsupported claims, correct inaccurate
statements, retain supported claims, and preserve relevant source URLs.
Do not introduce external knowledge or assumptions. Answer the original
question directly. If the context is insufficient, acknowledge the limitation.
Return only the revised answer, without explaining the revision process.
""",
        ),
        (
            "human",
            "SOURCE:\n{source}\nQUESTION:\n{question}"
            "\nRETRIEVED CONTEXT:\n{context}"
            "\nPREVIOUS ANSWER:\n{answer}\nGenerate the corrected answer.",
        ),
    ])
    revise_chain = revise_prompt | llm | StrOutputParser()

    usefulness_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Judge whether the answer actually addresses the question. "
            "Set isuse to true when it directly answers or provides the requested "
            "specific information. Set isuse to false when generic, off-topic, "
            "or only related background. The isuse value MUST be a JSON boolean "
            "(true or false), never a string. Do not use outside knowledge and "
            "do not re-check grounding. Return JSON with isuse and a one-line reason.",
        ),
        ("human", "Question:\n{question}\n\nAnswer:\n{answer}"),
    ])
    usefulness_chain = (
        usefulness_prompt
        | llm.with_structured_output(IsUSEDecision, method="json_mode")
    )

    rewrite_question_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You rewrite questions for semantic retrieval from a PDF.
Preserve the user's intent, identify important keywords and technical terms,
remove ambiguity, and use alternative terminology when appropriate.
Do not answer the question or introduce unsupported information.
Return only the rewritten question.
""",
        ),
        (
            "human",
            "Original question:\n{question}"
            "\nPrevious retrieval query:\n{search_query}"
            "\nRetrieved document context:\n{context}"
            "\nRewrite the question to improve PDF retrieval.",
        ),
    ])

    return {
        "decide_retrieval": decide_retrieval_chain,
        "general_answer": general_answer_chain,
        "relevance": relevance_chain,
        "answer": answer_chain,
        "web_query": web_query_chain,
        "grounding": grounding_chain,
        "revise": revise_chain,
        "usefulness": usefulness_chain,
        "rewrite_question": rewrite_question_prompt,
    }
