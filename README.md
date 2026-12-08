# Semantic Book Recommender

**Find books by describing them in plain English, then filter by genre and emotional tone.**

![Python](https://img.shields.io/badge/Python_3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6446?style=flat-square)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=flat-square&logo=openai&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-F97316?style=flat-square&logo=gradio&logoColor=white)

---

## Overview

Type something like *"a story about forgiveness"* and the app returns the closest matches from a catalogue of **5,197 books**, with cover art. Results come from **vector search over LLM embeddings**, can be narrowed with **zero-shot genre labels**, and re-ranked by **emotion scores** extracted from each description.

## Features

- **Semantic search:** descriptions and queries are embedded with OpenAI and matched in ChromaDB by meaning, not keywords.
- **Genre filter:** Fiction, Nonfiction, Children's Fiction, Children's Nonfiction. Missing labels are filled by a zero-shot classifier (`facebook/bart-large-mnli`) evaluated against known labels first.
- **Tone ranking:** each description is scored sentence by sentence with `j-hartmann/emotion-english-distilroberta-base`; results can be ranked as Happy, Surprising, Angry, Suspenseful or Sad.
- **Dashboard:** Gradio interface with query box, genre and tone dropdowns and a cover gallery.

## How it works

```
Kaggle "7k Books with Metadata"
  │
  ├─ 1. data-exploration.ipynb      clean, drop missing / short descriptions   → books_cleaned.csv
  ├─ 2. vector-search.ipynb         embed descriptions into ChromaDB           → tagged_description.txt
  ├─ 3. text-classification.ipynb   zero-shot Fiction / Nonfiction labels      → books_with_categories.csv
  ├─ 4. sentiment-analysis.ipynb    joy, sadness, fear, anger, surprise, …     → books_with_emotions.csv
  └─ 5. gradio-dashboard.py         query → top 50 by similarity → filter by genre → rank by tone → top 16
```

## Tech stack

| Layer | Technology |
|---|---|
| Data | pandas, NumPy, seaborn, matplotlib, kagglehub |
| Retrieval | LangChain, OpenAI embeddings, ChromaDB |
| NLP models | Hugging Face Transformers |
| Interface | Gradio |

## Getting started

### Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys)

### Installation

```bash
git clone https://github.com/ArrowBytes/book-recommender.git
cd book-recommender
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # add your OpenAI key
python gradio-dashboard.py
```

Open the URL Gradio prints (usually http://127.0.0.1:7860). The processed CSVs are committed, so the notebooks are only needed to rebuild the data; run them in the order above.

## Project structure

```
data-exploration.ipynb      cleaning and exploratory analysis
vector-search.ipynb         vector store and similarity search
text-classification.ipynb   zero-shot genre labelling
sentiment-analysis.ipynb    emotion scoring
gradio-dashboard.py         web app
books_*.csv                 output of each pipeline stage
tagged_description.txt      ISBN-tagged descriptions loaded into ChromaDB
```

## Roadmap

- Persist the Chroma index so the app doesn't re-embed on every start
- Open-source embedding model for fully offline use
- Deploy to Hugging Face Spaces

**Dataset:** [7k Books with Metadata](https://www.kaggle.com/datasets/dylanjcastillo/7k-books-with-metadata) by Dylan Castillo (Kaggle).

---

<sub>Built by <a href="https://github.com/ArrowBytes">Pramath Ram</a> · <a href="https://linkedin.com/in/pramathram">LinkedIn</a> · <a href="mailto:rampramath@gmail.com">Email</a></sub>
