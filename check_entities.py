"""
Quick diagnostic: runs ONLY entity extraction (no LLM calls, no retrieval)
against every report in the eval set, to find which ones extract zero
entities. This is instant — no waiting on Ollama.
"""

import pandas as pd
from src.ner import ClinicalEntityExtractor

df = pd.read_csv("data/eval/eval_set.csv")
extractor = ClinicalEntityExtractor()

for i, row in df.iterrows():
    entities = extractor.extract(row["report_text"])
    status = "OK" if entities else "!! NONE DETECTED !!"
    print(f"\n--- Report {i+1} [{status}] ---")
    print(row["report_text"][:100] + "...")
    print(f"Entities: {entities}")
    print(f"Gold tests expected: {row['gold_tests']}")