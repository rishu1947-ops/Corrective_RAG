# grader.py

from typing import Literal
from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


# =========================
# 1. OUTPUT SCHEMA
# =========================

class GradeDocuments(BaseModel):
    """
    Binary score for relevance check on retrieved documents.
    """
    binary_score: Literal["yes", "no"] = Field(
        description="Documents are relevant to the question: 'yes' or 'no'"
    )


# =========================
# 2. LLM SETUP (STRICT)
# =========================

llm = ChatOllama(model="llama3.2", temperature=0)
structured_llm_grader = llm.with_structured_output(GradeDocuments)


# =========================
# 3. PROMPT
# =========================

system_prompt = (
    "You are a grader assessing the relevance of a retrieved document to a user question. "
    "If the document contains keywords or semantic meaning related to the question, "
    "respond with 'yes'. Otherwise, respond with 'no'."
)

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        (
            "human",
            "Retrieved document:\n\n{document}\n\nUser question:\n{question}",
        ),
    ]
)


# =========================
# 4. GRADER CHAIN
# =========================

retrieval_grader = grade_prompt | structured_llm_grader


# =========================
# 5. TEST BLOCK
# =========================

if __name__ == "__main__":
    print("Testing Grader...\n")

    doc_text = "The iPhone 15 was released in September 2023."
    res = retrieval_grader.invoke(
        {
            "question": "When is the iPhone 15 release?",
            "document": doc_text,
        }
    )

    print(f"Binary Score: {res.binary_score}")
