"""
Hybrid Retrieval module.

Combines dense semantic retrieval (sentence-transformer embeddings +
ChromaDB) with sparse lexical retrieval (BM25), then fuses the two
result lists with Reciprocal Rank Fusion (RRF). This catches both
paraphrased/semantic matches (dense) and exact terminology like drug
names or lab codes (sparse) that embeddings sometimes miss.
"""

import os
import glob
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


def chunk_text(text, chunk_size=400, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks


class HybridRetriever:
    def __init__(
        self,
        guideline_dir="data/guidelines",
        embedding_model="pritamdeka/S-PubMedBert-MS-MARCO",
        chroma_path="data/chroma_store",
        collection_name="guidelines",
    ):
        self.guideline_dir = guideline_dir
        self.embedder = SentenceTransformer(embedding_model)

        self.chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.chroma_client.get_or_create_collection(collection_name)

        self.chunks = []       # list[str]
        self.chunk_ids = []    # list[str]
        self.bm25 = None

        self._build_index()

    def _build_index(self):
        # Skip rebuilding if the collection already has data
        if self.collection.count() > 0:
            self._load_chunks_for_bm25()
            return

        files = glob.glob(os.path.join(self.guideline_dir, "*.txt"))
        all_chunks, all_ids, all_metas = [], [], []

        for filepath in files:
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
            source_name = os.path.basename(filepath)
            for i, chunk in enumerate(chunk_text(text)):
                chunk_id = f"{source_name}::{i}"
                all_chunks.append(chunk)
                all_ids.append(chunk_id)
                all_metas.append({"source": source_name})

        if not all_chunks:
            print(f"[retrieval] No guideline .txt files found in {self.guideline_dir}")
            return

        embeddings = self.embedder.encode(all_chunks, show_progress_bar=False).tolist()
        self.collection.add(
            ids=all_ids,
            embeddings=embeddings,
            documents=all_chunks,
            metadatas=all_metas,
        )
        self.chunks = all_chunks
        self.chunk_ids = all_ids
        self.bm25 = BM25Okapi([c.lower().split() for c in all_chunks])

    def _load_chunks_for_bm25(self):
        stored = self.collection.get()
        self.chunks = stored["documents"]
        self.chunk_ids = stored["ids"]
        self.bm25 = BM25Okapi([c.lower().split() for c in self.chunks])

    def _dense_search(self, query, top_k=5):
        query_emb = self.embedder.encode([query]).tolist()
        results = self.collection.query(query_embeddings=query_emb, n_results=top_k)
        return list(zip(results["ids"][0], results["documents"][0]))

    def _sparse_search(self, query, top_k=5):
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(query.lower().split())
        ranked = sorted(zip(self.chunk_ids, self.chunks, scores), key=lambda x: x[2], reverse=True)
        return [(cid, chunk) for cid, chunk, _ in ranked[:top_k]]

    def retrieve(self, query, top_k=5, rrf_k=60):
        """
        Hybrid retrieval with Reciprocal Rank Fusion.
        Returns top_k (chunk_id, chunk_text) tuples, best first.
        """
        dense_results = self._dense_search(query, top_k=top_k * 2)
        sparse_results = self._sparse_search(query, top_k=top_k * 2)

        rrf_scores = {}
        chunk_lookup = {}

        for rank, (cid, chunk) in enumerate(dense_results):
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1.0 / (rrf_k + rank + 1)
            chunk_lookup[cid] = chunk

        for rank, (cid, chunk) in enumerate(sparse_results):
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1.0 / (rrf_k + rank + 1)
            chunk_lookup[cid] = chunk

        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(cid, chunk_lookup[cid]) for cid, _ in fused]


if __name__ == "__main__":
    retriever = HybridRetriever()
    results = retriever.retrieve("patient with chest pain and shortness of breath")
    for cid, chunk in results:
        print(f"--- {cid} ---")
        print(chunk[:200], "...\n")
