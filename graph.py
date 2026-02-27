# graph.py

from typing import List
from typing_extensions import TypedDict

from langchain_core.documents import Document
from langgraph.graph import START, END, StateGraph
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Local imports
from retriever import retrieve_documents
from grader import retrieval_grader, GradeDocuments


# =========================
# 1. GRAPH STATE
# =========================

class GraphState(TypedDict):
    question: str
    documents: List[Document]
    generation: str
    web_search: str


# =========================
# 2. NODES
# =========================

def retrieve(state: GraphState) -> GraphState:
    print("---RETRIEVE---")
    question = state["question"]

    documents = retrieve_documents(question)

    return {
        "question": question,
        "documents": documents,
        "generation": "",
        "web_search": "No",
    }


def grade_documents(state: GraphState) -> GraphState:
    print("---CHECK RELEVANCE---")

    question = state["question"]
    documents = state["documents"]

    filtered_docs: List[Document] = []
    web_search = "No"

    for d in documents:
        score = retrieval_grader.invoke(
            {"question": question, "document": d.page_content}
        )

        if score.binary_score.lower() == "yes":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            web_search = "Yes"

    return {
        "question": question,
        "documents": filtered_docs,
        "generation": "",
        "web_search": web_search,
    }


def transform_query(state: GraphState) -> GraphState:
    print("---TRANSFORM QUERY---")

    question = state["question"]
    documents = state["documents"]

    llm = ChatOllama(model="llama3.2", temperature=0)

    prompt = [
        ("system", "You are an expert at rewriting questions for better search retrieval."),
        ("human", f"Original question:\n{question}\n\nRewrite it to be more specific."),
    ]

    better_question = llm.invoke(prompt).content
    print(f"---TRANSFORMED QUERY: {better_question}---")

    return {
        "question": better_question,
        "documents": documents,
        "generation": "",
        "web_search": "Yes",
    }


def web_search_node(state: GraphState) -> GraphState:
    print("---WEB SEARCH---")

    question = state["question"]
    documents = state["documents"]

    search_tool = DuckDuckGoSearchRun()
    web_results = search_tool.invoke(question)

    documents.append(Document(page_content=web_results))

    return {
        "question": question,
        "documents": documents,
        "generation": "",
        "web_search": "No",
    }


def generate(state: GraphState) -> GraphState:
    print("---GENERATE---")

    question = state["question"]
    documents = state["documents"]

    llm = ChatOllama(model="llama3.2", temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Answer the question using the provided context. If unsure, say you don't know."),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )

    chain = prompt | llm | StrOutputParser()

    generation = chain.invoke(
        {
            "question": question,
            "context": "\n\n".join(d.page_content for d in documents),
        }
    )

    return {
        "question": question,
        "documents": documents,
        "generation": generation,
        "web_search": "No",
    }


# =========================
# 3. CONDITIONAL LOGIC
# =========================

def decide_to_generate(state: GraphState) -> str:
    print("---DECIDE FLOW---")

    if state["web_search"] == "Yes":
        print("---DECISION: TRANSFORM QUERY---")
        return "transform_query"

    print("---DECISION: GENERATE---")
    return "generate"


# =========================
# 4. BUILD GRAPH
# =========================

workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("transform_query", transform_query)
workflow.add_node("web_search_node", web_search_node)
workflow.add_node("generate", generate)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")

workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "transform_query": "transform_query",
        "generate": "generate",
    },
)

workflow.add_edge("transform_query", "web_search_node")
workflow.add_edge("web_search_node", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()

def answer_question(question: str) -> str:
    inputs = {
        "question": question,
        "documents": [],
        "generation": "",
        "web_search": "No",
    }

    final_output = None
    for output in app.stream(inputs):
        for _, value in output.items():
            final_output = value

    return final_output["generation"]


# =========================
# 5. EXECUTION
# =========================

if __name__ == "__main__":

    print("\n--- TEST 1: INTERNAL KNOWLEDGE ---")
    inputs: GraphState = {
        "question": "What is Task Decomposition?",
        "documents": [],
        "generation": "",
        "web_search": "No",
    }

    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"Finished Node: {key}")

    print("\nFinal Answer:")
    print(value["generation"])

    print("\n--- TEST 2: EXTERNAL KNOWLEDGE ---")
    inputs = {
        "question": "Who won the Super Bowl in 2024?",
        "documents": [],
        "generation": "",
        "web_search": "No",
    }

    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"Finished Node: {key}")

    print("\nFinal Answer:")
    print(value["generation"])
