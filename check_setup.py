"""
Quick environment check — run this after `pip install -r requirements.txt`
to confirm every dependency is importable, and that Ollama is reachable.

Usage: python check_setup.py
"""

import importlib
import sys

REQUIRED_PACKAGES = [
    ("streamlit", "streamlit"),
    ("ollama", "ollama"),
    ("sentence_transformers", "sentence-transformers"),
    ("chromadb", "chromadb"),
    ("faiss", "faiss-cpu"),          # import name differs from pip name
    ("rank_bm25", "rank-bm25"),
    ("transformers", "transformers"),
    ("torch", "torch"),
    ("rouge_score", "rouge-score"),
    ("sacrebleu", "sacrebleu"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("pypdf", "pypdf"),
    ("sklearn", "scikit-learn"),
]

OPTIONAL_PACKAGES = [
    ("spacy", "spacy (for scispaCy NER model)"),
]


def check_imports():
    print("=== Checking required packages ===")
    missing = []
    for import_name, pip_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(import_name)
            print(f"  OK    {pip_name}")
        except ImportError:
            print(f"  MISSING  {pip_name}  ->  pip install {pip_name}")
            missing.append(pip_name)

    print("\n=== Checking optional packages ===")
    for import_name, label in OPTIONAL_PACKAGES:
        try:
            importlib.import_module(import_name)
            print(f"  OK    {label}")
        except ImportError:
            print(f"  MISSING  {label}  (pipeline still runs via keyword fallback)")

    return missing


def check_scispacy_model():
    print("\n=== Checking scispaCy NER model ===")
    try:
        import spacy
        spacy.load("en_core_sci_md")
        print("  OK    en_core_sci_md model found")
    except Exception:
        print("  MISSING  en_core_sci_md model not found (optional — keyword fallback will be used)")
        print("           Install with:")
        print("           pip install https://s3-us-west-2.amazonaws.com/ai2-s2-research/scispacy/20220101/en_core_sci_md-0.5.4.tar.gz")


def check_ollama():
    print("\n=== Checking Ollama connection ===")
    try:
        import ollama
        models = ollama.list()
        model_names = [m.get("name", m.get("model", "")) for m in models.get("models", [])]
        if model_names:
            print(f"  OK    Ollama is running. Installed models: {', '.join(model_names)}")
        else:
            print("  WARNING  Ollama is running but no models are pulled yet.")
            print("           Run: ollama pull llama3.1:8b")
    except Exception as e:
        print(f"  FAILED  Could not connect to Ollama: {e}")
        print("          Make sure Ollama is installed (https://ollama.com) and running:")
        print("          ollama serve")


if __name__ == "__main__":
    missing = check_imports()
    check_scispacy_model()
    check_ollama()

    print("\n=== Summary ===")
    if missing:
        print(f"Missing required packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        sys.exit(1)
    else:
        print("All required Python packages are installed.")
        print("If Ollama checks above failed, install/start Ollama and pull a model before running the app.")
