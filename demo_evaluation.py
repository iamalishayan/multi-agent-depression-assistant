#!/usr/bin/env python3
"""
Demo: RAG Evaluation with your Mental Health System
Shows how the evaluation would work with sample data
"""

import json
from main_system import MentalHealthSystem

def demo_evaluation():
    """Demonstrate RAG evaluation process"""
    print("="*60)
    print("RAG EVALUATION DEMO")
    print("="*60)
    
    # Initialize system
    print("\nInitializing Mental Health Support System...")
    system = MentalHealthSystem()
    
    # Sample test questions
    test_questions = [
        {
            "question": "I've been feeling really down lately and can't sleep at night. What should I do?",
            "category": "Depression & Sleep"
        },
        {
            "question": "I feel anxious all the time and it's affecting my work. How can I manage this?", 
            "category": "Anxiety Management"
        },
        {
            "question": "I feel so alone and isolated. I don't know how to connect with people.",
            "category": "Social Isolation"
        }
    ]
    
    print(f"\nTesting {len(test_questions)} sample questions...")
    
    results = []
    
    for i, test_case in enumerate(test_questions, 1):
        print(f"\n--- Question {i}: {test_case['category']} ---")
        print(f"Q: {test_case['question']}")
        
        # Get RAG response
        try:
            result = system.process_user_input(test_case['question'])
            
            # Get retrieved documents
            relevant_docs = system.knowledge_agent.retrieve(test_case['question'])
            
            print(f"\n📊 System Response:")
            print(f"   - Retrieved {len(relevant_docs)} relevant documents")
            print(f"   - Emotion Analysis: {result['emotion_analysis']}")
            print(f"   - Generated {len(result['recommendations']['recommendations'])} recommendations")
            print(f"   - Response length: {len(result['response'])} characters")
            
            # In real evaluation, we would compute RAGAS metrics here
            # For demo, we'll simulate them
            simulated_metrics = {
                "context_precision": 0.85,
                "context_recall": 0.78,
                "faithfulness": 0.92,
                "answer_relevancy": 0.88
            }
            
            print(f"   - Simulated RAGAS Metrics: {simulated_metrics}")
            
            results.append({
                "question": test_case['question'],
                "category": test_case['category'],
                "num_docs": len(relevant_docs),
                "response_length": len(result['response']),
                "metrics": simulated_metrics
            })
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    
    if results:
        # Calculate averages
        avg_metrics = {}
        metric_names = ['context_precision', 'context_recall', 'faithfulness', 'answer_relevancy']
        
        for metric in metric_names:
            avg_metrics[metric] = sum(r['metrics'][metric] for r in results) / len(results)
        
        print(f"✅ Successfully evaluated {len(results)} questions")
        print(f"\n📈 Average RAGAS Metrics:")
        for metric, score in avg_metrics.items():
            print(f"   {metric.replace('_', ' ').title()}: {score:.3f}")
        
        overall_score = sum(avg_metrics.values()) / len(avg_metrics)
        print(f"\n🎯 Overall RAG Performance: {overall_score:.3f}/1.000")
        
        print(f"\n📋 Category Breakdown:")
        for result in results:
            print(f"   {result['category']}: {result['num_docs']} docs retrieved, "
                  f"{result['response_length']} char response")
    
    print("\n" + "="*60)
    print("TO RUN FULL EVALUATION:")
    print("="*60)
    print("1. Install dependencies: pip install pandas numpy matplotlib seaborn")
    print("2. Run: python3 rag_evaluation.py")
    print("3. View generated charts in evaluation_results/ folder")
    print("\nThe full evaluation will:")
    print("• Test 8 different mental health scenarios") 
    print("• Compute real or simulated RAGAS metrics")
    print("• Generate 4 visualization charts (bar, radar, heatmap, distributions)")
    print("• Save detailed results to CSV and JSON files")

if __name__ == "__main__":
    demo_evaluation()