#!/usr/bin/env python3
"""Test Knowledge Retrieval Agent individually"""

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from agents import KnowledgeRetrievalAgent

TEST_INPUT = (
    "I've been feeling really down lately, finding it hard to get out of bed, "
    "and nothing seems enjoyable anymore. I just feel so alone."
)

def main():
    print("="*60)
    print("KNOWLEDGE RETRIEVAL AGENT TEST")
    print("="*60)
    
    print("\n--- Loading Vector Store ---")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    print("✓ Vector store loaded")
    
    agent = KnowledgeRetrievalAgent(vector_store, top_k=5)
    
    print(f"\nInput: {TEST_INPUT}")
    print("\nCalling agent.retrieve()...")
    
    docs = agent.retrieve(TEST_INPUT)
    
    print(f"\n--- Retrieved {len(docs)} Documents ---\n")
    
    if len(docs) == 0:
        print("⚠ No documents retrieved!")
    else:
        for i, doc in enumerate(docs, 1):
            print(f"[Document {i}]")
            print(f"  Source: {doc.metadata.get('source', 'unknown')}")
            print(f"  Type: {doc.metadata.get('type', 'unknown')}")
            print(f"  Category: {doc.metadata.get('category', 'N/A')}")
            print(f"  Content Preview: {doc.page_content[:200]}...")
            print()
    
    # Test with different queries
    print("\n--- Testing Different Queries ---")
    test_queries = [
        "I can't sleep at night",
        "I feel anxious all the time",
        "I need motivation"
    ]
    
    for query in test_queries:
        docs = agent.retrieve(query)
        print(f"Query: '{query}' -> {len(docs)} docs")

if __name__ == "__main__":
    main()
