#!/usr/bin/env python3
"""Test script to verify ChromaDB vector store is working"""

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Load vector store
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Test query
test_query = "I've been feeling really down lately, finding it hard to get out of bed"

print("Testing vector store retrieval...")
print(f"Query: {test_query}\n")

# Try direct similarity search
results = vector_store.similarity_search(test_query, k=5)
print(f"Found {len(results)} documents\n")

for i, doc in enumerate(results, 1):
    print(f"[{i}] Source: {doc.metadata.get('source', 'unknown')}")
    print(f"    Type: {doc.metadata.get('type', 'unknown')}")
    print(f"    Content: {doc.page_content[:150]}...\n")

# Try as retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 5})
retriever_results = retriever.get_relevant_documents(test_query)
print(f"\nRetriever found {len(retriever_results)} documents")
