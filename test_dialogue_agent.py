#!/usr/bin/env python3
"""Test Dialogue Agent individually"""

import json
import os
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from agents import EmotionAnalysisAgent, KnowledgeRetrievalAgent, RecommendationAgent, DialogueAgent

TEST_INPUT = (
    "I've been feeling really down lately, finding it hard to get out of bed, "
    "and nothing seems enjoyable anymore. I just feel so alone."
)

def main():
    print("="*60)
    print("DIALOGUE AGENT TEST")
    print("="*60)
    
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    llm = Ollama(model="llama3:8b", base_url=ollama_host)
    
    # Get all previous outputs
    print("\n--- Preparing Input Data ---")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    
    emotion_agent = EmotionAnalysisAgent(llm)
    knowledge_agent = KnowledgeRetrievalAgent(vector_store)
    recommendation_agent = RecommendationAgent(llm)
    
    emotion_analysis = emotion_agent.analyze(TEST_INPUT)
    relevant_docs = knowledge_agent.retrieve(TEST_INPUT)
    recommendations = recommendation_agent.generate_recommendations(emotion_analysis, relevant_docs)
    
    print(f"Emotion Analysis: {emotion_analysis}")
    print(f"Retrieved {len(relevant_docs)} documents")
    print(f"Generated {len(recommendations.get('recommendations', []))} recommendations")
    
    # Test dialogue agent
    print("\n--- Testing Dialogue Agent ---")
    agent = DialogueAgent(llm)
    
    print(f"\nUser Input: {TEST_INPUT}")
    print("\nCalling agent.generate_response()...")
    
    response = agent.generate_response(TEST_INPUT, emotion_analysis, recommendations)
    
    print("\n--- Generated Response ---")
    print(response)
    print("--- END RESPONSE ---")
    
    # Analysis
    print("\n--- Response Analysis ---")
    print(f"Response Length: {len(response)} characters")
    print(f"Contains empathy words: {'yes' if any(word in response.lower() for word in ['sorry', 'understand', 'here for you']) else 'no'}")
    print(f"Mentions recommendations: {'yes' if 'breath' in response.lower() or 'talk' in response.lower() else 'no'}")

if __name__ == "__main__":
    main()
