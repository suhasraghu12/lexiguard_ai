"""
retriever.py
------------
Hybrid retriever that combines dense vector search (cosine similarity via ChromaDB)
and sparse keyword search (BM25) using Reciprocal Rank Fusion (RRF).
Automatically fetches and indexes chunks dynamically on start.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import torch
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config


def get_embedding_model() -> SentenceTransformer:
    """
    Initializes and returns the local SentenceTransformer embedding model.
    Uses CUDA if available, otherwise defaults to CPU.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(config.EMBEDDING_MODEL_NAME, device=device)


def tokenize_text(text: str) -> List[str]:
    """
    Tokenizes a string into lowercase alphanumeric words for BM25.
    """
    return re.findall(r'\w+', text.lower())


def expand_legal_query(layman_query: str) -> str:
    """
    Translates a layman's description of a legal scenario into a set of relevant
    formal legal concepts, statutory terms, and keywords to bridge the vocabulary gap.
    """
    import os
    import google.generativeai as genai
    
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("[Query Expansion] GOOGLE_API_KEY missing, skipping translation.")
        return layman_query

    print(f"[Query Expansion] Translating layman query: '{layman_query}'...")
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(config.GENERATION_MODEL)
        
        prompt = f"""
        You are an expert legal scholar. Your task is to translate a layman's description of a situation or legal question into a set of relevant legal keywords, statutory terminology, and formal legal concepts.
        
        Original query: "{layman_query}"
        
        Output only a clean, space-separated list of legal keywords, synonyms, and relevant statutory terms. Do not include any conversational filler, markdown formatting, introductory text, or explanations.
        """
        
        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.0, "max_output_tokens": 150}
        )
        expanded_keywords = response.text.strip()
        fused_query = f"{layman_query} {expanded_keywords}"
        print(f"[Query Expansion] Fused Query: '{fused_query}'")
        return fused_query
    except Exception as e:
        print(f"[Query Expansion Warning] Failed to expand query: {e}")
        return layman_query


class HybridRetriever:
    """
    Retrieves legal documents by fusing local dense vector search and BM25 sparse search
    using Reciprocal Rank Fusion (RRF) algorithm.
    """
    def __init__(self, collection_name: str = config.CHROMA_COLLECTION_NAME) -> None:
        print(f"[Retriever] Initializing Hybrid Retriever for collection '{collection_name}'...")
        self.chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_PERSIST_DIR))
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self.embedding_model = get_embedding_model()
        
        # Placeholders for BM25 state
        self.corpus_ids: List[str] = []
        self.corpus_docs: List[str] = []
        self.corpus_metadatas: List[Dict[str, Any]] = []
        self.bm25: Optional[BM25Okapi] = None
        
        # Load corpus and initialize BM25
        self.refresh_bm25_corpus()

    def refresh_bm25_corpus(self) -> None:
        """
        Fetches all current chunks from ChromaDB and instantiates the BM25 search index.
        """
        print("[Retriever] Syncing BM25 index with current ChromaDB corpus...")
        data = self.collection.get()
        
        if not data or not data["ids"]:
            print("[Retriever] Warning: ChromaDB corpus is empty. BM25 is uninitialized.")
            self.corpus_ids = []
            self.corpus_docs = []
            self.corpus_metadatas = []
            self.bm25 = None
            return

        self.corpus_ids = data["ids"]
        self.corpus_docs = data["documents"] or []
        self.corpus_metadatas = data["metadatas"] or []

        # Tokenize corpus for BM25
        tokenized_corpus = [tokenize_text(doc) for doc in self.corpus_docs]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print(f"[Retriever] Successfully indexed {len(self.corpus_docs)} chunks in BM25.")

    def _dense_search(self, query: str, candidate_k: int) -> List[Dict[str, Any]]:
        """
        Performs dense vector retrieval via local cosine-similarity search.
        """
        # Embed the query
        query_vector = self.embedding_model.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        # Query ChromaDB
        dense_results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=candidate_k
        )

        candidates: List[Dict[str, Any]] = []
        if not dense_results["ids"] or not dense_results["ids"][0]:
            return candidates

        for idx, (chunk_id, doc, metadata, distance) in enumerate(zip(
            dense_results["ids"][0],
            dense_results["documents"][0],
            dense_results["metadatas"][0],
            dense_results["distances"][0]
        )):
            # Convert cosine distance (1 - similarity) back to similarity score
            similarity = 1.0 - distance
            candidates.append({
                "chunk_id": chunk_id,
                "text": doc,
                "metadata": metadata,
                "score": float(similarity),
                "rank": idx + 1
            })

        return candidates

    def _sparse_search(self, query: str, candidate_k: int) -> List[Dict[str, Any]]:
        """
        Performs sparse lexical retrieval via the BM25 algorithm.
        """
        if self.bm25 is None or not self.corpus_docs:
            return []

        query_tokens = tokenize_text(query)
        scores = self.bm25.get_scores(query_tokens)

        # Sort indices by score descending
        top_indices = np.argsort(scores)[::-1][:candidate_k]

        candidates: List[Dict[str, Any]] = []
        for rank_idx, corpus_idx in enumerate(top_indices):
            score = float(scores[corpus_idx])
            # Only keep matches that actually share at least some lexical overlap
            if score <= 0.0:
                continue

            candidates.append({
                "chunk_id": self.corpus_ids[corpus_idx],
                "text": self.corpus_docs[corpus_idx],
                "metadata": self.corpus_metadatas[corpus_idx],
                "score": score,
                "rank": rank_idx + 1
            })

        return candidates

    def retrieve(self, query: str, top_k: int = config.TOP_K, expand_query: bool = True) -> List[Dict[str, Any]]:
        """
        Fuses dense and sparse retrieval lists using Reciprocal Rank Fusion (RRF).
        Returns the top-K retrieved chunks with fusion score details.
        Automatically expands layman queries into formal legal concepts using Gemini if expand_query is True.
        """
        # Safety check: if DB is empty, run sync first
        if not self.corpus_docs:
            self.refresh_bm25_corpus()
            if not self.corpus_docs:
                print("[Retriever] Empty database, returning no candidates.")
                return []

        search_query = query
        if expand_query:
            search_query = expand_legal_query(query)

        candidate_k = config.RETRIEVAL_CANDIDATE_K

        # 1. Fetch dense candidates
        dense_candidates = self._dense_search(search_query, candidate_k)

        # 2. Fetch sparse candidates
        sparse_candidates = self._sparse_search(search_query, candidate_k)

        # 3. Consolidate documents
        doc_map: Dict[str, Dict[str, Any]] = {}
        for d in dense_candidates:
            doc_map[d["chunk_id"]] = {"text": d["text"], "metadata": d["metadata"]}
        for s in sparse_candidates:
            doc_map[s["chunk_id"]] = {"text": s["text"], "metadata": s["metadata"]}

        # 4. Perform Reciprocal Rank Fusion (RRF)
        fused_scores: Dict[str, float] = {}
        for chunk_id in doc_map:
            dense_rank = next((d["rank"] for d in dense_candidates if d["chunk_id"] == chunk_id), None)
            sparse_rank = next((s["rank"] for s in sparse_candidates if s["chunk_id"] == chunk_id), None)

            # RRF Formula: Score(d) = w_dense / (RRF_K + rank_dense) + w_sparse / (RRF_K + rank_sparse)
            dense_term = config.RRF_DENSE_WEIGHT / (config.RRF_K + dense_rank) if dense_rank is not None else 0.0
            sparse_term = config.RRF_SPARSE_WEIGHT / (config.RRF_K + sparse_rank) if sparse_rank is not None else 0.0

            fused_scores[chunk_id] = dense_term + sparse_term

        # 5. Retrieve top-K candidates ordered by fused score descending
        sorted_ids = sorted(fused_scores.keys(), key=lambda cid: fused_scores[cid], reverse=True)[:top_k]

        results: List[Dict[str, Any]] = []
        for rank_idx, chunk_id in enumerate(sorted_ids):
            # Track what search system contributed the chunk
            in_dense = any(d["chunk_id"] == chunk_id for d in dense_candidates)
            in_sparse = any(s["chunk_id"] == chunk_id for s in sparse_candidates)
            source = "hybrid" if (in_dense and in_sparse) else ("dense" if in_dense else "sparse")

            results.append({
                "chunk_id": chunk_id,
                "text": doc_map[chunk_id]["text"],
                "metadata": doc_map[chunk_id]["metadata"],
                "rrf_score": float(fused_scores[chunk_id]),
                "rank": rank_idx + 1,
                "source": source
            })

        return results


if __name__ == "__main__":
    # Small command line test loop for manual validation
    print("\n--- Legal RAG Retriever Testing Mode ---")
    retriever = HybridRetriever()
    
    test_queries = [
        "What is the punishment for murder under Section 302?",
        "What constitutes the offence of theft and how is it punished?",
        "Explain extortion with an example of defamation blackmail"
    ]
    
    for q in test_queries:
        print(f"\nQuery: '{q}'")
        res = retriever.retrieve(q, top_k=3)
        for doc in res:
            print(f"  Rank {doc['rank']} | ID: {doc['chunk_id']} | Source: {doc['source']} | Score: {doc['rrf_score']:.5f}")
            print(f"  Text: {doc['text'][:140]}...")
            print("-" * 50)
