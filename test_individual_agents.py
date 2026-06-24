#!/usr/bin/env python3
"""Test each agent individually to diagnose issues"""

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

def test_emotion_agent():
    print("\n" + "="*60)
    print("TESTING EMOTION ANALYSIS AGENT")
    print("="*60)
    
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    llm = Ollama(model="llama3:8b", base_url=ollama_host)
    
    agent = EmotionAnalysisAgent(llm)
    
    print(f"\nInput: {TEST_INPUT}")
    print("\nCalling agent.analyze()...")
    
    try:
        # Get raw response first
        raw_response = agent.chain.invoke({"user_input": TEST_INPUT})
        print(f"\n--- RAW LLM RESPONSE ---")
        print(raw_response)
        print(f"--- END RAW RESPONSE ---\n")
        
        # Try parsing
        try:
            parsed = json.loads(raw_response)
            print("✓ Successfully parsed as JSON")
            print(json.dumps(parsed, indent=2))
        except json.JSONDecodeError as e:
            print(f"✗ JSON parsing failed: {e}")
            print("Using fallback response")
            
    except Exception as e:
        print(f"✗ Error invoking agent: {e}")
    
    # Now test the full analyze method
    print("\nTesting full analyze() method:")
    result = agent.analyze(TEST_INPUT)
    print(json.dumps(result, indent=2))

def test_knowledge_agent():
    print("\n" + "="*60)
    print("TESTING KNOWLEDGE RETRIEVAL AGENT")
    print("="*60)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    
    agent = KnowledgeRetrievalAgent(vector_store)
    
    print(f"\nInput: {TEST_INPUT}")
    print("\nCalling agent.retrieve()...")
    
    try:
        docs = agent.retrieve(TEST_INPUT)
        print(f"\n✓ Retrieved {len(docs)} documents")
        
        for i, doc in enumerate(docs, 1):
            print(f"\n[Doc {i}]")
            print(f"  Source: {doc.metadata.get('source', 'unknown')}")
            print(f"  Type: {doc.metadata.get('type', 'unknown')}")
            print(f"  Content: {doc.page_content[:200]}...")
            
    except Exception as e:
        print(f"✗ Error: {e}")

def test_recommendation_agent():
    print("\n" + "="*60)
    print("TESTING RECOMMENDATION AGENT")
    print("="*60)
    
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    llm = Ollama(model="llama3:8b", base_url=ollama_host)
    
    # Get emotion analysis and docs first
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    
    emotion_agent = EmotionAnalysisAgent(llm)
    knowledge_agent = KnowledgeRetrievalAgent(vector_store)
    
    emotion_analysis = emotion_agent.analyze(TEST_INPUT)
    relevant_docs = knowledge_agent.retrieve(TEST_INPUT)
    
    print(f"\nEmotion analysis: {emotion_analysis}")
    print(f"Using {len(relevant_docs)} documents")
    
    agent = RecommendationAgent(llm)
    
    print("\nCalling agent.generate_recommendations()...")
    
    try:
        # Get raw response first
        docs_text = "\n".join([doc.page_content for doc in relevant_docs])
        raw_response = agent.chain.invoke({
            "emotion_analysis": json.dumps(emotion_analysis),
            "relevant_docs": docs_text
        })
        print(f"\n--- RAW LLM RESPONSE ---")
        print(raw_response)
        print(f"--- END RAW RESPONSE ---\n")
        
        # Try parsing
        try:
            parsed = json.loads(raw_response)
            print("✓ Successfully parsed as JSON")
            print(json.dumps(parsed, indent=2))
        except json.JSONDecodeError as e:
            print(f"✗ JSON parsing failed: {e}")
            print("Using fallback response")
            
    except Exception as e:
        print(f"✗ Error: {e}")
    
    # Test full method
    print("\nTesting full generate_recommendations() method:")
    result = agent.generate_recommendations(emotion_analysis, relevant_docs)
    print(json.dumps(result, indent=2))

def test_dialogue_agent():
    print("\n" + "="*60)
    print("TESTING DIALOGUE AGENT")
    print("="*60)
    
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    llm = Ollama(model="llama3:8b", base_url=ollama_host)
    
    # Get previous outputs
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
    
    agent = DialogueAgent(llm)
    
    print(f"\nInput: {TEST_INPUT}")
    print("\nCalling agent.generate_response()...")
    
    try:
        response = agent.generate_response(TEST_INPUT, emotion_analysis, recommendations)
        print(f"\n✓ Generated response:")
        print(response)
    except Exception as e:
        print(f"✗ Error: {e}")

if __name__ == "__main__":
    print("Starting individual agent tests...")
    
    test_emotion_agent()
    test_knowledge_agent()
    test_recommendation_agent()
    test_dialogue_agent()
    
    print("\n" + "="*60)
    print("ALL TESTS COMPLETE")
    print("="*60)
