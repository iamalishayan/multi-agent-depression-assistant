# Multi Agent Depression Assistant

An AI-powered mental health support system that uses a **multi-agent architecture** to analyze emotions, retrieve relevant knowledge, generate personalized recommendations, and respond with empathetic dialogue. Built with LangChain, Ollama (LLaMA 3), ChromaDB, and Streamlit.

> **Disclaimer:** This project is for educational and research purposes only. It is **not** a substitute for professional mental health care. If you or someone you know is in crisis, please contact a qualified mental health professional or emergency services.

## Features

- **Emotion Analysis Agent** — Detects sentiment, depression indicators, emotional themes, and urgency from user input
- **Knowledge Retrieval Agent** — RAG-based search over a mental health knowledge base (articles, exercises, quotes)
- **Recommendation Agent** — Produces personalized coping strategies and resource suggestions
- **Dialogue Agent** — Generates warm, empathetic conversational responses
- **Streamlit UI** — Chat interface with optional emotion analysis debug panel
- **Docker support** — Run the app and Ollama together via Docker Compose
- **RAG evaluation** — Optional RAGAS-based evaluation pipeline for measuring retrieval quality

## Architecture

```
User Input
    │
    ▼
┌─────────────────────┐
│ EmotionAnalysisAgent│  → sentiment, themes, urgency
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│KnowledgeRetrievalAgent│ → relevant docs from ChromaDB
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│ RecommendationAgent │  → coping strategies & resources
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│   DialogueAgent     │  → empathetic final response
└─────────────────────┘
```

## Prerequisites

- **Python 3.10+**
- **[Ollama](https://ollama.com/)** with the `llama3:8b` model pulled:
  ```bash
  ollama pull llama3:8b
  ```
- A local mental health knowledge base (see [Data setup](#data-setup) below)

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/multi-agent-depression-assistant.git
cd multi-agent-depression-assistant
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Optional — for RAG evaluation and plotting:

```bash
pip install -r evaluation_requirements.txt
```

### 4. Configure environment (optional)

```bash
cp .env.example .env
```

Set `OLLAMA_HOST` if Ollama is not running on `http://localhost:11434`.

## Data setup

The `data/` directory is **not included** in this repository. Create it locally with the following structure:

```
data/
├── articles/          # Plain-text mental health articles (.txt)
├── exercises.csv      # Coping exercises (CSV)
└── quotes.csv         # Inspirational quotes (CSV)
```

**`exercises.csv`** columns: `exercise_name`, `category`, `description`, `duration`

**`quotes.csv`** columns: `quote`, `author`, `category`

After adding your data, build the vector store:

```bash
python knowledge_base_setup.py
```

This creates a ChromaDB index in `./chroma_db`. For a lightweight fallback (no embeddings), you can instead run:

```bash
python simple_knowledge_setup.py
```

## Usage

### Streamlit web app

```bash
./run_app.sh
# or
streamlit run ui.py --server.port 8501
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Command-line demo

```bash
python main_system.py
```

### Inspect individual agent outputs

```bash
python extract_agent_outputs.py
```

## Docker

Run the app and Ollama together:

```bash
docker compose up --build
```

Mount your local `data/` and `chroma_db/` directories (see `docker-compose.yml`). After the Ollama container is healthy, pull the model inside it:

```bash
docker compose exec ollama ollama pull llama3:8b
```

The Streamlit UI will be available at [http://localhost:8501](http://localhost:8501).

## Testing

Run individual agent tests:

```bash
python test_emotion_agent.py
python test_knowledge_agent.py
python test_recommendation_agent.py
python test_dialogue_agent.py
python test_vector_store.py
```

Run the full pipeline test:

```bash
python test_system.py
python test_system_quick.py
python test_individual_agents.py
```

## Evaluation

Check evaluation dependencies:

```bash
python check_eval_deps.py
```

Run a quick demo evaluation:

```bash
python demo_evaluation.py
```

Full RAG evaluation (requires optional RAGAS packages — see `evaluation_requirements.txt`):

```bash
python rag_evaluation.py
```

## Project structure

```
.
├── agents.py                  # Four specialized agents
├── main_system.py             # Orchestrates the multi-agent pipeline
├── ui.py                      # Streamlit chat interface
├── knowledge_base_setup.py    # Build ChromaDB vector store from data/
├── simple_knowledge_setup.py  # Lightweight JSON fallback knowledge base
├── rag_evaluation.py          # RAGAS-based evaluation pipeline
├── demo_evaluation.py         # Quick evaluation demo
├── extract_agent_outputs.py   # Debug script for agent outputs
├── requirements.txt
├── evaluation_requirements.txt
├── Dockerfile
├── docker-compose.yml
├── run_app.sh
└── test_*.py                  # Unit and integration tests
```

## Tech stack

| Component        | Technology                          |
|------------------|-------------------------------------|
| LLM              | Ollama — LLaMA 3 8B                 |
| Orchestration    | LangChain                           |
| Embeddings       | HuggingFace `all-MiniLM-L6-v2`      |
| Vector store     | ChromaDB                            |
| UI               | Streamlit                           |
| Evaluation       | RAGAS (optional), Matplotlib, Seaborn |

## License

This project was developed as part of an academic course. Add your preferred license before publishing.