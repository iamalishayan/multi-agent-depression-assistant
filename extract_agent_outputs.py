import json
from main_system import MentalHealthSystem

TEST_INPUT = (
    "I've been feeling really down lately, finding it hard of get out of bed, "
    "and nothing seems enjoyable anymore. I just feel feel so alone."
)

def show_agent_outputs(user_input: str):
    system = MentalHealthSystem()
    print("\n================ USER INPUT ================")
    print(user_input)

    # Emotion Analysis
    emotion_analysis = system.emotion_agent.analyze(user_input)
    print("\n=== EmotionAnalysisAgent Output ===")
    print(json.dumps(emotion_analysis, indent=2))

    # Knowledge Retrieval
    relevant_docs = system.knowledge_agent.retrieve(user_input)
    print("\n=== KnowledgeRetrievalAgent Output ({} docs) ===".format(len(relevant_docs)))
    if not relevant_docs:
        print("No documents retrieved (may be using fallback knowledge base or empty store).")
    else:
        for i, doc in enumerate(relevant_docs, 1):
            snippet = doc.page_content[:300].replace("\n", " ")
            source = doc.metadata.get("source", "unknown")
            dtype = doc.metadata.get("type", "unknown")
            print(f"[{i}] Source: {source} | Type: {dtype}\nSnippet: {snippet}...")

    # Recommendations
    recommendations = system.recommendation_agent.generate_recommendations(emotion_analysis, relevant_docs)
    print("\n=== RecommendationAgent Output ===")
    print(json.dumps(recommendations, indent=2))

    # Dialogue Response
    dialogue_response = system.dialogue_agent.generate_response(user_input, emotion_analysis, recommendations)
    print("\n=== DialogueAgent Output ===")
    print(dialogue_response)

    print("\n================ END OF AGENT OUTPUTS ================\n")

if __name__ == "__main__":
    import sys
    # Allow passing a custom input text via command line arguments.
    # Usage: python extract_agent_outputs.py "Your text here"
    if len(sys.argv) > 1:
        custom_input = " ".join(sys.argv[1:])
        show_agent_outputs(custom_input)
    else:
        show_agent_outputs(TEST_INPUT)
