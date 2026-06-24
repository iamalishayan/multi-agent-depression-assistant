#!/usr/bin/env python3
"""Quick test to verify system works before running Streamlit"""

from main_system import MentalHealthSystem

def test_system():
    print("Initializing system...")
    system = MentalHealthSystem()
    
    test_input = "I wish I knew how to explain what's going on in my head. It's not sadness exactly. More like an emptiness that doesn't leave"
    
    print(f"\nTest Input: {test_input}")
    print("\nProcessing...")
    
    result = system.process_user_input(test_input)
    
    print("\n" + "="*60)
    print("EMOTION ANALYSIS")
    print("="*60)
    print(result["emotion_analysis"])
    
    print("\n" + "="*60)
    print("RECOMMENDATIONS")
    print("="*60)
    for rec in result["recommendations"]["recommendations"]:
        print(f"\n{rec['title']} ({rec['type']})")
        print(f"  {rec['description']}")
        print(f"  Source: {rec['source']}")
    
    print("\n" + "="*60)
    print("RESPONSE")
    print("="*60)
    print(result["response"][:300] + "...")
    
    # Check if using fallback
    if result["emotion_analysis"]["sentiment_score"] == -0.3:
        print("\n⚠️  WARNING: Using fallback emotion analysis")
    else:
        print("\n✓ Emotion analysis working correctly")
    
    if result["recommendations"]["recommendations"][0]["title"] == "Deep Breathing Exercise":
        print("⚠️  WARNING: Using fallback recommendations")
    else:
        print("✓ Recommendations working correctly")

if __name__ == "__main__":
    test_system()
