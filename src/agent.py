"""
PolicyBot - LangGraph Agent
Multi-step reasoning agent: retrieve → assess relevance → generate answer or escalate
"""

import os
from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

from ingestion import load_vectorstore

load_dotenv()

# --- State Definition ---
class AgentState(TypedDict):
    query: str
    retrieved_docs: List[str]
    relevance_score: str       # "relevant" or "not_relevant"
    answer: str
    sources: List[str]
    needs_escalation: bool


# --- LLM ---
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# --- Node 1: Retrieve ---
def retrieve(state: AgentState) -> AgentState:
    """Search ChromaDB for relevant document chunks."""
    vectorstore = load_vectorstore()
    results = vectorstore.similarity_search(state["query"], k=4)

    retrieved_docs = [doc.page_content for doc in results]
    sources = list(set([doc.metadata.get("source", "unknown") for doc in results]))

    print(f"\n[Retrieve] Found {len(retrieved_docs)} chunks from: {sources}")
    return {**state, "retrieved_docs": retrieved_docs, "sources": sources}


# --- Node 2: Assess Relevance ---
def assess_relevance(state: AgentState) -> AgentState:
    """Ask LLM whether retrieved docs are relevant to the query."""
    context = "\n\n".join(state["retrieved_docs"])

    messages = [
        SystemMessage(content="""You are a relevance assessor. 
Given a question and some document excerpts, decide if the documents contain enough information to answer the question.
Reply with ONLY one word: 'relevant' or 'not_relevant'."""),
        HumanMessage(content=f"Question: {state['query']}\n\nDocument excerpts:\n{context}")
    ]

    response = llm.invoke(messages)
    relevance = response.content.strip().lower()

    print(f"[Assess] Relevance: {relevance}")
    needs_escalation = relevance != "relevant"
    return {**state, "relevance_score": relevance, "needs_escalation": needs_escalation}


# --- Node 3: Generate Answer ---
def generate_answer(state: AgentState) -> AgentState:
    """Generate a grounded answer based on retrieved documents."""
    context = "\n\n".join(state["retrieved_docs"])
    sources_str = "\n".join(state["sources"])

    messages = [
        SystemMessage(content="""You are a helpful policy assistant. 
Answer the question based ONLY on the provided document excerpts.
Be specific and cite relevant details from the documents.
At the end, always mention which document(s) your answer is based on."""),
        HumanMessage(content=f"Question: {state['query']}\n\nDocument excerpts:\n{context}\n\nSources:\n{sources_str}")
    ]

    response = llm.invoke(messages)
    print(f"[Generate] Answer generated.")
    return {**state, "answer": response.content}


# --- Node 4: Escalate ---
def escalate(state: AgentState) -> AgentState:
    """Return a clear 'not found' response when docs aren't relevant."""
    answer = (
        f"I couldn't find specific information about '{state['query']}' "
        f"in the uploaded documents. "
        f"Please try rephrasing your question or check if the relevant document has been uploaded."
    )
    print(f"[Escalate] Not enough relevant information found.")
    return {**state, "answer": answer}


# --- Routing Logic ---
def route_after_assessment(state: AgentState) -> str:
    """Decide next node based on relevance assessment."""
    if state["needs_escalation"]:
        return "escalate"
    return "generate_answer"


# --- Build Graph ---
def build_agent():
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("retrieve", retrieve)
    graph.add_node("assess_relevance", assess_relevance)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("escalate", escalate)

    # Add edges
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "assess_relevance")
    graph.add_conditional_edges(
        "assess_relevance",
        route_after_assessment,
        {
            "generate_answer": "generate_answer",
            "escalate": "escalate"
        }
    )
    graph.add_edge("generate_answer", END)
    graph.add_edge("escalate", END)

    return graph.compile()


# --- Run Agent ---
def ask(question: str) -> dict:
    agent = build_agent()
    initial_state = AgentState(
        query=question,
        retrieved_docs=[],
        relevance_score="",
        answer="",
        sources=[],
        needs_escalation=False
    )
    result = agent.invoke(initial_state)
    return result


# --- Test ---
if __name__ == "__main__":
    test_questions = [
        "What is land tax in Victoria?",
        "How does the Commercial and Industrial Property Tax work?",
        "What is the interest rate on Mars?"   # should escalate
    ]

    for q in test_questions:
        print(f"\n{'='*60}")
        print(f"Question: {q}")
        print('='*60)
        result = ask(q)
        print(f"\nAnswer:\n{result['answer']}")
        print(f"\nSources: {result['sources']}")