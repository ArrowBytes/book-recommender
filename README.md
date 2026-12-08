# 📚 Semantic Book Recommender

A book recommendation system that understands **what a reader is asking for in plain English**. Describe the book you want ("a story about forgiveness", "a detective seeking revenge"), optionally pick a category and an emotional tone, and the app returns the most relevant titles with covers.

It combines **vector search over LLM embeddings**, **zero-shot text classification** and **emotion analysis** over a catalogue of **5,197 books**, served through an interactive **Gradio** dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6446)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Gradio](https://img.shields.io/badge/Gradio-UI-F97316?logo=gradio&logoColor=white)

---

## How it works

```
Kaggle 7k books dataset
        │
        ▼
1. data-exploration.ipynb     clean data, drop missing / too-short descriptions  → books_cleaned.csv
        │
        ▼
2. vector-search.ipynb        embed each description (OpenAI) into ChromaDB      → tagged_description.txt
        │
        ▼
3. text-classification.ipynb  zero-shot Fiction / Nonfiction labels             → books_with_categories.csv
        │                     (facebook/bart-large-mnli)
        ▼
4. sentiment-analysis.ipynb   per-book emotion scores: joy, sadness, fear,       → books_with_emotions.csv
        │                     anger, surprise, disgust, neutral
        │                     (j-hartmann/emotion-english-distilroberta-base)
        ▼
5. gradio-dashboard.py        query → top-50 semantic matches → filter by category → rank by tone
```

1. **Semantic search:** each book description is embedded with OpenAI embeddings and stored in a Chroma vector database. A user query is embedded the same way and matched by similarity, so results depend on meaning, not keywords.
2. **Category filter:** books are grouped into simple categories (Fiction, Nonfiction, Children's Fiction, Children's Nonfiction). Missing labels are filled in with a zero-shot classifier.
3. **Tone ranking:** every description is split into sentences and scored with a fine-tuned emotion model. The maximum score per emotion is kept, so results can be ranked as *Happy*, *Surprising*, *Angry*, *Suspenseful* or *Sad*.

## Features

- Natural-language book search powered by embeddings and a vector store
- Zero-shot genre classification with a Hugging Face NLI model
- Emotion scoring for tone-aware recommendations
- Gradio dashboard with cover-art gallery, category and tone dropdowns

## Tech stack

| Area | Tools |
|---|---|
| Data processing | pandas, NumPy, seaborn, matplotlib, kagglehub |
| Embeddings & retrieval | LangChain, OpenAI Embeddings, ChromaDB |
| NLP models | Hugging Face Transformers (`bart-large-mnli`, `emotion-english-distilroberta-base`) |
| Interface | Gradio |

## Getting started

### Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys) (used to embed descriptions and queries)

### Run the dashboard

```bash
git clone https://github.com/ArrowBytes/Book-Recommender.git
cd Book-Recommender

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then put your OpenAI key in .env
python gradio-dashboard.py
```

Open the local URL Gradio prints (usually http://127.0.0.1:7860).

The processed CSVs are included, so the notebooks are only needed if you want to rebuild the data from scratch. Run them in the order shown above.

## Project structure

```
data-exploration.ipynb      cleaning and exploratory analysis
vector-search.ipynb         building the vector store and testing similarity search
text-classification.ipynb   zero-shot category labelling
sentiment-analysis.ipynb    emotion scoring
gradio-dashboard.py         the web app
books_*.csv                 data produced at each stage
tagged_description.txt      ISBN-tagged descriptions loaded into ChromaDB
cover-not-found.jpg         fallback cover image
```

## Dataset

[7k Books with Metadata](https://www.kaggle.com/datasets/dylanjcastillo/7k-books-with-metadata) by Dylan Castillo on Kaggle.

## Possible improvements

- Persist the Chroma index to disk so the app does not re-embed descriptions on every start
- Swap in an open-source embedding model to run fully offline
- Deploy the dashboard to Hugging Face Spaces
