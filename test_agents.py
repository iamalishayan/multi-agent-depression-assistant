# test_agents.py
import unittest
from agents import EmotionAnalysisAgent, KnowledgeRetrievalAgent
from langchain_community.llms import Ollama

class TestAgents(unittest.TestCase):
    def setUp(self):
        self.llm = Ollama(model="llama3")
        self.emotion_agent = EmotionAnalysisAgent(self.llm)
    
    def test_emotion_analysis(self):
        result = self.emotion_agent.analyze("I'm feeling sad today")
        self.assertIn("sentiment_score", result)
        self.assertIn("depression_indicators", result)
        self.assertIn("emotional_themes", result)
        self.assertIn("urgency_level", result)

if __name__ == "__main__":
    unittest.main()