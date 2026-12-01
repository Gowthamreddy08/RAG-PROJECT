# RAG-Based Medical Report Summarization with Clinical Decision Support and Test Recommendations

An agentic Retrieval-Augmented Generation (RAG) system that summarizes patient reports,
generates precaution recommendations, and suggests diagnostic tests — with every output
traced to a source and passed through an automated safety-validation layer.

**Zero-cost by design:** every component — embeddings, vector store, retrieval, NER,
the groundedness model, and the LLM itself — runs locally on free, open-weight models.
No API key, no per-request charges, no internet required after initial model downloads.

## Architecture

```
Patient Report
     |
     v
Clinical NER (scispaCy / keyword fallback)  --> extracted symptoms, labs, findings
     |
     v
Hybrid Retrieval (dense embeddings + BM25 + Reciprocal Rank Fusion)
     |                          |
     v                          v
Guideline corpus (ChromaDB)   Structured symptom-test-precaution KB (CSV)
     |__________________________|
                 |
                 v
   LLM Synthesis: Summary / Precautions / Test recommendations
                 |
                 v
   Safety Validation: groundedness (NLI) check + rule-based KB cross-check
                 |
                 v
   Streamlit UI: results + source attribution + validation badges
                 |
                 v
   Evaluation: ROUGE/BLEU (summary) + precision/recall/F1 (tests) + groundedness rate
```

## Setup (all free, all local)

1. **Install Ollama** (the local LLM runtime) from https://ollama.com — available
   for Windows, macOS, and Linux, no account or payment needed.

2. **Pull the model** (one-time download, ~4.7GB):
   ```bash
   ollama pull llama3.1:8b
   ```
   Optional: `ollama pull meditron:7b` if you want to try the medical-domain
   model instead (swap `MODEL_NAME` in `src/llm_pipeline.py`).

3. **Create a virtual environment and install Python dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

4. **Install the scispaCy biomedical NER model** (optional but recommended —
   the pipeline falls back to keyword matching against the structured KB
   if this isn't installed, so you can run it without this step first):
   ```bash
   pip install https://s3-us-west-2.amazonaws.com/ai2-s2-research/scispacy/20220101/en_core_sci_md-0.5.4.tar.gz
   ```

5. **Make sure Ollama is running**, then launch the app:
   ```bash
   ollama serve          # starts the local model server (skip if already running)
   streamlit run app.py
   ```
   First run will build the ChromaDB index from the guideline `.txt` files
   in `data/guidelines/`, and download the NLI groundedness model — subsequent
   runs reuse both, so startup gets faster after the first time.

**Hardware note:** an 8B model runs on CPU with 8GB+ RAM (16GB more comfortable),
though responses will be slower than with a GPU. If your machine struggles,
try a smaller model like `ollama pull llama3.2:3b` and update `MODEL_NAME` accordingly
— you'll trade some output quality for speed.

## Project structure

```
medical_rag_project/
├── app.py                       # Streamlit UI
├── run_evaluation.py            # Batch evaluation script
├── requirements.txt
├── src/
│   ├── ner.py                   # Clinical entity extraction
│   ├── knowledge_base.py        # Structured symptom-test-precaution lookup
│   ├── retrieval.py             # Hybrid dense + sparse retrieval
│   ├── llm_pipeline.py          # Summarizer / CDS / test-recommender LLM stages
│   ├── safety_validation.py     # Groundedness (NLI) + rule-based checks
│   ├── evaluation.py            # ROUGE/BLEU + precision/recall metrics
│   └── pipeline.py              # End-to-end orchestrator
├── data/
│   ├── guidelines/              # Source .txt clinical guideline documents
│   ├── structured_kb/           # symptom_test_map.csv (the structured KB)
│   ├── reports/                 # Sample/MTSamples patient reports go here
│   ├── eval/                    # eval_set.csv for batch evaluation
│   └── chroma_store/            # Auto-created vector index (gitignore this)
```

## Extending this for the full project

- **Add more guideline documents** to `data/guidelines/` (WHO/CDC/NICE text
  files) — the retriever indexes every `.txt` file in that folder automatically.
- **Expand `symptom_test_map.csv`** with more conditions — this is what backs
  both test recommendations and the rule-based safety check, so a richer
  table directly improves both accuracy and evaluation scores.
- **Add MTSamples reports** to `data/reports/` and build out `data/eval/eval_set.csv`
  with real gold-standard annotations (ask a clinician contact, or annotate
  carefully yourself with guideline references) for a defensible evaluation.
- **Swap the LLM backend**: `src/llm_pipeline.py`'s `call_llm()` is the only
  place that talks to the model — change `MODEL_NAME` to try a different
  Ollama model (e.g. `meditron:7b`, `mistral:7b`, `qwen2.5:7b`) without
  touching anything else in the pipeline. A paid hosted API can also be
  swapped back in here later if you ever want stronger output quality.
- **Run `python run_evaluation.py`** once `data/eval/eval_set.csv` is populated
  to get your ROUGE/BLEU/precision/recall/groundedness numbers for the report.

## Disclaimer

This system is intended as a clinician-assistive decision-support tool.
It is not validated for, and must not be used for, autonomous diagnosis
or treatment decisions.
