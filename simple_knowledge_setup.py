# simple_knowledge_setup.py
import os
import json
from pathlib import Path

def create_simple_vector_data():
    """Create a simple knowledge base without heavy dependencies"""
    
    # Create chroma_db directory
    os.makedirs("chroma_db", exist_ok=True)
    
    # Read the articles
    articles_dir = Path("data/articles")
    documents = []
    
    if articles_dir.exists():
        for file_path in articles_dir.glob("*.txt"):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                documents.append({
                    "content": content,
                    "source": str(file_path),
                    "type": "article"
                })
    
    # Read exercises
    exercises_file = Path("data/exercises.csv")
    if exercises_file.exists():
        with open(exercises_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            header = lines[0].strip().split(',')
            for line in lines[1:]:
                values = line.strip().split(',')
                exercise_dict = dict(zip(header, values))
                documents.append({
                    "content": f"Exercise: {exercise_dict.get('exercise_name', '')}\nCategory: {exercise_dict.get('category', '')}\nDescription: {exercise_dict.get('description', '')}\nDuration: {exercise_dict.get('duration', '')}",
                    "source": "exercises.csv",
                    "type": "exercise"
                })
    
    # Read quotes
    quotes_file = Path("data/quotes.csv")
    if quotes_file.exists():
        with open(quotes_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            header = lines[0].strip().split(',')
            for line in lines[1:]:
                values = line.strip().split(',')
                quote_dict = dict(zip(header, values))
                documents.append({
                    "content": f"Quote: {quote_dict.get('quote', '')}\nAuthor: {quote_dict.get('author', '')}\nCategory: {quote_dict.get('category', '')}",
                    "source": "quotes.csv",
                    "type": "quote"
                })
    
    # Save simple knowledge base
    with open("chroma_db/simple_knowledge.json", 'w', encoding='utf-8') as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)
    
    print(f"Created simple knowledge base with {len(documents)} documents")
    return documents

if __name__ == "__main__":
    create_simple_vector_data()