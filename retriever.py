# retriever.py

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_ollama import OllamaEmbeddings


def hybrid_retrieve(
    query,
    bm25,
    vector,
    k=4,
    w_dense=0.6,
    w_sparse=0.4,
    rrf_k=60,
):
    dense_docs = vector.invoke(query)
    sparse_docs = bm25.invoke(query)

    scores = {}
    doc_store = {}

    # Dense retriever contribution
    for rank, doc in enumerate(dense_docs):
        key = doc.page_content
        doc_store[key] = doc
        scores[key] = scores.get(key, 0.0) + w_dense / (rrf_k + rank + 1)

    # Sparse retriever contribution
    for rank, doc in enumerate(sparse_docs):
        key = doc.page_content
        doc_store[key] = doc
        scores[key] = scores.get(key, 0.0) + w_sparse / (rrf_k + rank + 1)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return [doc_store[key] for key, _ in ranked[:k]]


def build_retrievers():
    """
    Builds and returns BM25 and Vector retrievers.
    """

    # 1. Load data
    urls = ["https://lilianweng.github.io/posts/2023-06-23-agent/"]
    docs = [WebBaseLoader(url).load() for url in urls]
    docs_list = [d for sublist in docs for d in sublist]

    # 2. Split documents
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500,
        chunk_overlap=100,
    )
    doc_splits = text_splitter.split_documents(docs_list)

    # 3. Dense retriever (Chroma + Ollama embeddings)
    embedding = OllamaEmbeddings(model="nomic-embed-text")

    vectorstore = Chroma.from_documents(
        documents=doc_splits,
        collection_name="rag-chroma",
        embedding=embedding,
    )
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    # 4. Sparse retriever (BM25)
    bm25_retriever = BM25Retriever.from_documents(doc_splits)
    bm25_retriever.k = 6

    return bm25_retriever, vector_retriever

def retrieve_documents(question: str):
    bm25, vector = build_retrievers()
    return hybrid_retrieve(
        query=question,
        bm25=bm25,
        vector=vector,
        k=4,
        w_dense=0.7,
        w_sparse=0.3,
    )


# ------------------ Test Block ------------------

if __name__ == "__main__":
    print("Initializing hybrid retriever...")

    bm25, vector = build_retrievers()

    query = "What is Task Decomposition?"

    results = hybrid_retrieve(
        query=query,
        bm25=bm25,
        vector=vector,
        k=4,
        w_dense=0.7,
        w_sparse=0.3,
    )

    print(f"Found {len(results)} documents\n")
    print("Top result preview:\n")
    print(results[0].page_content[:300])
