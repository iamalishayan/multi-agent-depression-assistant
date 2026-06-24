#!/usr/bin/env python3
"""Test Emotion Analysis Agent individually"""

import json
import os
from langchain_community.llms import Ollama
from agents import EmotionAnalysisAgent

TEST_INPUT = (
    "I've been feeling really down lately, finding it hard to get out of bed, "
    "and nothing seems enjoyable anymore. I just feel so alone."
)

def main():
    print("="*60)
    print("EMOTION ANALYSIS AGENT TEST")
    print("="*60)
    
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    llm = Ollama(model="llama3:8b", base_url=ollama_host)
    
    agent = EmotionAnalysisAgent(llm)
    
    print(f"\nInput: {TEST_INPUT}")
    print("\nCalling agent.analyze()...")
    
    # Get raw response
    print("\n--- Getting RAW LLM Response ---")
    raw_response = agent.chain.invoke({"user_input": TEST_INPUT})
    print(raw_response)
    print("--- END RAW RESPONSE ---\n")
    
    # Test full analyze method
    print("--- Testing Full analyze() Method ---")
    result = agent.analyze(TEST_INPUT)
    print("\nParsed Result:")
    print(json.dumps(result, indent=2))
    
    # Validate result
    print("\n--- Validation ---")
    if result.get("sentiment_score") == -0.3:
        print("⚠ Using fallback values (parsing failed)")
    else:
        print("✓ Successfully parsed LLM response")
    
    print(f"\nSentiment Score: {result['sentiment_score']}")
    print(f"Depression Indicators: {result['depression_indicators']}/10")
    print(f"Emotional Themes: {', '.join(result['emotional_themes'])}")
    print(f"Urgency Level: {result['urgency_level']}")

if __name__ == "__main__":
    main()
