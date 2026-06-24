# agents.py
import json
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import BaseOutputParser
from typing import Dict, List

class EmotionAnalysisAgent:
    def __init__(self, llm):
        self.llm = llm
        self.prompt = PromptTemplate(
            input_variables=["user_input"],
            template="""
            Analyze the emotional state in this text and provide:
            1. Sentiment score (-1 to 1)
            2. Depression indicators (scale 1-10)
            3. Key emotional themes
            4. Urgency level (low, medium, high)
            
            Text: {user_input}
            
            Response in JSON format:
            {{
                "sentiment_score": float,
                "depression_indicators": int,
                "emotional_themes": [str],
                "urgency_level": str
            }}
            """
        )
        self.chain = self.prompt | self.llm
    
    def analyze(self, user_input):
        try:
            response = self.chain.invoke({"user_input": user_input})
            # Extract JSON from response (LLM may wrap it with explanatory text)
            response_text = response.strip()
            
            # Try to find JSON block in the response
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            
            if start_idx != -1 and end_idx > start_idx:
                json_str = response_text[start_idx:end_idx]
                return json.loads(json_str)
            else:
                # Try parsing entire response
                return json.loads(response_text)
                
        except (json.JSONDecodeError, ValueError) as e:
            print(f"EmotionAnalysisAgent JSON parsing failed: {e}")
            # Fallback response if JSON parsing fails
            return {
                "sentiment_score": -0.3,
                "depression_indicators": 5,
                "emotional_themes": ["sadness", "uncertainty"],
                "urgency_level": "medium"
            }

class KnowledgeRetrievalAgent:
    def __init__(self, vector_store=None, top_k=5):
        self.vector_store = vector_store
        self.top_k = top_k
        # Load simple knowledge base as fallback
        self.simple_kb = self._load_simple_knowledge()
    
    def _load_simple_knowledge(self):
        import json
        try:
            with open("chroma_db/simple_knowledge.json", 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return []
    
    def retrieve(self, query):
        # If vector store is available, use it
        if self.vector_store:
            try:
                # Use direct similarity_search instead of retriever
                return self.vector_store.similarity_search(query, k=self.top_k)
            except Exception as e:
                print(f"Vector store retrieval failed: {e}")
                pass
        
        # Fallback to simple keyword search
        query_lower = query.lower()
        relevant_docs = []
        for doc in self.simple_kb:
            content_lower = doc['content'].lower()
            # Simple keyword matching
            if any(word in content_lower for word in query_lower.split() if len(word) > 2):
                # Create a simple document-like object
                class SimpleDoc:
                    def __init__(self, content, metadata=None):
                        self.page_content = content
                        self.metadata = metadata or {}
                
                relevant_docs.append(SimpleDoc(doc['content'], {"source": doc['source'], "type": doc['type']}))
        
        return relevant_docs[:self.top_k]

class RecommendationAgent:
    def __init__(self, llm):
        self.llm = llm
        self.prompt = PromptTemplate(
            input_variables=["emotion_analysis", "relevant_docs"],
            template="""
            Based on the emotional analysis: {emotion_analysis}
            And relevant resources: {relevant_docs}
            
            Generate 2-3 personalized recommendations that:
            1. Address the specific emotional state
            2. Include coping strategies or exercises
            3. Provide relevant quotes or insights
            4. Suggest professional resources if needed
            
            Response in JSON format:
            {{
                "recommendations": [
                    {{
                        "type": str,
                        "title": str,
                        "description": str,
                        "source": str
                    }}
                ]
            }}
            """
        )
        self.chain = self.prompt | self.llm
    
    def generate_recommendations(self, emotion_analysis, relevant_docs):
        try:
            docs_text = "\n".join([doc.page_content for doc in relevant_docs])
            response = self.chain.invoke({
                "emotion_analysis": json.dumps(emotion_analysis),
                "relevant_docs": docs_text
            })
            
            # Extract JSON from response (LLM may wrap it with explanatory text or code blocks)
            response_text = response.strip()
            
            # Remove markdown code blocks if present
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()
            
            # Try to find JSON block in the response
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            
            if start_idx != -1 and end_idx > start_idx:
                json_str = response_text[start_idx:end_idx]
                parsed = json.loads(json_str)
                
                # Validate structure
                if "recommendations" in parsed and isinstance(parsed["recommendations"], list):
                    return parsed
                else:
                    raise ValueError("Invalid recommendations structure")
            else:
                # Try parsing entire response
                parsed = json.loads(response_text)
                if "recommendations" in parsed:
                    return parsed
                else:
                    raise ValueError("No recommendations key found")
                
        except (json.JSONDecodeError, ValueError) as e:
            print(f"RecommendationAgent JSON parsing failed: {e}")
            print(f"Raw response preview: {response[:200] if 'response' in locals() else 'N/A'}")
            # Fallback recommendations
            return {
                "recommendations": [
                    {
                        "type": "coping_strategy",
                        "title": "Deep Breathing Exercise",
                        "description": "Try taking 5 deep breaths, counting to 4 on the inhale and 6 on the exhale.",
                        "source": "Mental Health First Aid"
                    },
                    {
                        "type": "resource",
                        "title": "Talk to Someone",
                        "description": "Consider reaching out to a trusted friend, family member, or mental health professional.",
                        "source": "General Guidance"
                    }
                ]
            }

class DialogueAgent:
    def __init__(self, llm):
        self.llm = llm
        self.prompt = PromptTemplate(
            input_variables=["user_input", "emotion_analysis", "recommendations"],
            template="""
            As an empathetic mental health assistant, respond to:
            User input: {user_input}
            Emotional state: {emotion_analysis}
            Recommendations: {recommendations}
            
            Provide a response that:
            1. Acknowledges their feelings
            2. Shows empathy and understanding
            3. Incorporates the recommendations naturally
            4. Encourages continued conversation
            5. Is warm, supportive, and non-judgmental
            
            Response:
            """
        )
        self.chain = self.prompt | self.llm
    
    def generate_response(self, user_input, emotion_analysis, recommendations):
        try:
            response = self.chain.invoke({
                "user_input": user_input,
                "emotion_analysis": json.dumps(emotion_analysis),
                "recommendations": json.dumps(recommendations)
            })
            return response.strip()
        except Exception:
            # Fallback response
            return "I understand you're going through a difficult time. Your feelings are valid, and I'm here to support you. Sometimes it helps to take things one step at a time. Would you like to talk more about what's on your mind?"