#!/usr/bin/env python3
"""Test Recommendation Agent individually"""

import json
import os
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from agents import EmotionAnalysisAgent, KnowledgeRetrievalAgent, RecommendationAgent

TEST_INPUT = (
    "I've been feeling really down lately, finding it hard to get out of bed, "
    "and nothing seems enjoyable anymore. I just feel so alone."
)

def main():
    print("="*60)
    print("RECOMMENDATION AGENT TEST")
    print("="*60)
    
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    llm = Ollama(model="llama3:8b", base_url=ollama_host)
    
    # Get emotion analysis and docs
    print("\n--- Preparing Input Data ---")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    
    emotion_agent = EmotionAnalysisAgent(llm)
    knowledge_agent = KnowledgeRetrievalAgent(vector_store)
    
    emotion_analysis = emotion_agent.analyze(TEST_INPUT)
    relevant_docs = knowledge_agent.retrieve(TEST_INPUT)
    
    print(f"Emotion Analysis: {emotion_analysis}")
    print(f"Retrieved {len(relevant_docs)} documents")
    
    # Test recommendation agent
    print("\n--- Testing Recommendation Agent ---")
    agent = RecommendationAgent(llm)
    
    print("\nCalling agent.generate_recommendations()...")
    
    # Get raw response
    print("\n--- Getting RAW LLM Response ---")
    docs_text = "\n".join([doc.page_content for doc in relevant_docs])
    raw_response = agent.chain.invoke({
        "emotion_analysis": json.dumps(emotion_analysis),
        "relevant_docs": docs_text
    })
    print(raw_response)
    print("--- END RAW RESPONSE ---\n")
    
    # Test full method
    print("--- Testing Full generate_recommendations() Method ---")
    result = agent.generate_recommendations(emotion_analysis, relevant_docs)
    print("\nParsed Result:")
    print(json.dumps(result, indent=2))
    
    # Validate result
    print("\n--- Validation ---")
    if len(result.get("recommendations", [])) > 0:
        rec = result["recommendations"][0]
        if rec.get("title") == "Deep Breathing Exercise":
            print("⚠ Using fallback recommendations (parsing failed)")
        else:
            print("✓ Successfully generated personalized recommendations")
        
        print(f"\nTotal Recommendations: {len(result['recommendations'])}")
        for i, rec in enumerate(result['recommendations'], 1):
            print(f"\n[{i}] {rec['title']}")
            print(f"    Type: {rec['type']}")
            print(f"    Description: {rec['description'][:100]}...")
            print(f"    Source: {rec['source']}")

if __name__ == "__main__":
    main()
