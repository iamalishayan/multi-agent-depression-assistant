# test_system.py
from main_system import MentalHealthSystem

def test_system():
    system = MentalHealthSystem()
    
    # Test cases with different emotional states
    test_cases = [
        "I'm feeling really down today",
        "I'm worried about my future",
        "I'm having trouble sleeping",
        "I feel anxious all the time"
    ]
    
    for test_input in test_cases:
        result = system.process_user_input(test_input)
        print(f"Input: {test_input}")
        print(f"Response: {result['response'][:100]}...")
        print(f"Recommendations: {len(result['recommendations']['recommendations'])}")
        print("-" * 50)

if __name__ == "__main__":
    test_system()