# main_system.py
import json
import os
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from agents import EmotionAnalysisAgent, KnowledgeRetrievalAgent, RecommendationAgent, DialogueAgent

class MentalHealthSystem:
    def __init__(self, vector_store_path="./chroma_db"):
        # Get Ollama host from environment variable, default to localhost for local development
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        
        # Initialize LLM
        self.llm = Ollama(model="llama3:8b", base_url=ollama_host)
        
        # Load vector store
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_store = Chroma(
            persist_directory=vector_store_path,
            embedding_function=embeddings
        )
        
        # Initialize agents
        self.emotion_agent = EmotionAnalysisAgent(self.llm)
        self.knowledge_agent = KnowledgeRetrievalAgent(self.vector_store)
        self.recommendation_agent = RecommendationAgent(self.llm)
        self.dialogue_agent = DialogueAgent(self.llm)
    
    def process_user_input(self, user_input):
        # Step 1: Analyze emotion
        emotion_analysis = self.emotion_agent.analyze(user_input)
        
        # Step 2: Retrieve relevant knowledge
        relevant_docs = self.knowledge_agent.retrieve(user_input)
        
        # Step 3: Generate recommendations
        recommendations = self.recommendation_agent.generate_recommendations(
            emotion_analysis, relevant_docs
        )
        
        # Step 4: Create empathetic dialogue
        response = self.dialogue_agent.generate_response(
            user_input, emotion_analysis, recommendations
        )
        
        return {
            "response": response,
            "recommendations": recommendations,
            "emotion_analysis": emotion_analysis
        }

# Example usage
if __name__ == "__main__":
    system = MentalHealthSystem()
    
    user_input = "I've been feeling really down lately and don't know what to do."
    result = system.process_user_input(user_input)
    
    print("Response:", result["response"])
    print("Recommendations:", result["recommendations"])