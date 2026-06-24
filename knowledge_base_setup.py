# knowledge_base_setup.py
import os
import json
import pandas as pd
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Simple document class compatible with LangChain
class SimpleDoc:
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}
    
    def __repr__(self):
        return f"SimpleDoc(page_content='{self.page_content[:50]}...', metadata={self.metadata})"

def load_documents(data_dir):
    """Load documents from various sources"""
    documents = []
    
    # Load articles
    articles_dir = f"{data_dir}/articles"
    if os.path.exists(articles_dir):
        for file in os.listdir(articles_dir):
            if file.endswith(".txt"):
                try:
                    loader = TextLoader(f"{articles_dir}/{file}", encoding='utf-8')
                    loaded_docs = loader.load()
                    # Ensure metadata has source and type
                    for doc in loaded_docs:
                        doc.metadata['source'] = f"data/articles/{file}"
                        doc.metadata['type'] = 'article'
                    documents.extend(loaded_docs)
                except Exception as e:
                    print(f"Warning: Could not load {file}: {e}")
    
    # Load exercises
    exercises_path = f"{data_dir}/exercises.csv"
    if os.path.exists(exercises_path):
        try:
            exercises_df = pd.read_csv(exercises_path)
            for _, row in exercises_df.iterrows():
                content = (
                    f"Exercise: {row['exercise_name']}\n"
                    f"Category: {row['category']}\n"
                    f"Description: {row['description']}\n"
                    f"Duration: {row['duration']}"
                )
                documents.append(SimpleDoc(page_content=content, metadata={
                    "source": "exercises.csv",
                    "type": "exercise",
                    "category": row['category']
                }))
        except Exception as e:
            print(f"Warning: Could not load exercises: {e}")

    # Load quotes
    quotes_path = f"{data_dir}/quotes.csv"
    if os.path.exists(quotes_path):
        try:
            quotes_df = pd.read_csv(quotes_path)
            for _, row in quotes_df.iterrows():
                content = (
                    f"Quote: \"{row['quote']}\"\n"
                    f"Author: {row['author']}\n"
                    f"Category: {row['category']}"
                )
                documents.append(SimpleDoc(page_content=content, metadata={
                    "source": "quotes.csv",
                    "type": "quote",
                    "category": row['category']
                }))
        except Exception as e:
            print(f"Warning: Could not load quotes: {e}")
    
    print(f"Loaded {len(documents)} documents total")
    return documents

def chunk_documents(documents, chunk_size=400, chunk_overlap=50):
    """Split documents into chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks from {len(documents)} documents")
    return chunks

def create_vector_store(chunks, persist_directory="./chroma_db"):
    """Create and persist vector store"""
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    return vector_store

# Main execution
if __name__ == "__main__":
    print("Starting knowledge base setup...")
    documents = load_documents("data")
    
    if not documents:
        print("ERROR: No documents loaded! Check your data directory.")
        exit(1)
    
    chunks = chunk_documents(documents)
    
    if not chunks:
        print("ERROR: No chunks created! Check document processing.")
        exit(1)
    
    print(f"Creating vector store with {len(chunks)} chunks...")
    vector_store = create_vector_store(chunks)
    print("✓ Knowledge base created successfully!")
    print(f"  - Total documents: {len(documents)}")
    print(f"  - Total chunks: {len(chunks)}")
    print(f"  - Stored in: ./chroma_db")