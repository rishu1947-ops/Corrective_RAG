# app.py

import streamlit as st
from graph import answer_question

st.set_page_config(
    page_title="CRAG Assistant",
    page_icon="🧠",
    layout="centered",
)

st.title("🧠 CRAG: Corrective RAG Assistant")
st.caption("Hybrid Retrieval • Self-Correcting • Hallucination-Aware")

# User input
question = st.text_input(
    "Ask a question:",
    placeholder="e.g. What is Task Decomposition?",
)

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            answer = answer_question(question)

        st.subheader("Answer")
        st.write(answer)
