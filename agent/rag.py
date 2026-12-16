"""Retrieval-Augmented Generation over the user's "life documents".

Markdown files in /knowledge (insurance policy, bill terms, lease, clinic info)
are chunked, embedded and stored in a ChromaDB vector store. The agent calls
`search_life_docs` to ground its decisions (late fees, grace periods, ...).

Embeddings: Gemini `gemini-embedding-001` when GOOGLE_API_KEY is set, otherwise
a local hashing embedder so the app and tests still run offline.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")


class HashingEmbedding(EmbeddingFunction):
    """Tiny offline bag-of-words embedder (fallback only)."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        vecs = []
        for text in input:
            v = [0.0] * self.dim
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            vecs.append([x / n for x in v])
        return vecs

    @staticmethod
    def name() -> str:
        return "lifeops-hashing"


class GeminiEmbedding(EmbeddingFunction):
    def __init__(self, api_key: str):
        from google import genai
        self.client = genai.Client(api_key=api_key)

    def __call__(self, input: Documents) -> Embeddings:
        res = self.client.models.embed_content(model=EMBED_MODEL, contents=list(input))
        return [e.values for e in res.embeddings]

    @staticmethod
    def name() -> str:
        return "lifeops-gemini"


def chunk_markdown(text: str, source: str) -> list[tuple[str, dict]]:
    """Split on headings, so each chunk is one section of a document."""
    chunks, title = [], source
    for block in re.split(r"\n(?=#{1,3} )", text):
        block = block.strip()
        if not block:
            continue
        if block.startswith("# "):
            title = block.splitlines()[0][2:].strip()
        chunks.append((block, {"source": source, "doc_title": title}))
    return chunks


_collection = None
_embedder_name = None


def get_collection():
    global _collection, _embedder_name
    if _collection is not None:
        return _collection
    key = os.getenv("GOOGLE_API_KEY")
    embedder: EmbeddingFunction = HashingEmbedding()
    if key:
        try:
            g = GeminiEmbedding(key)
            g(["ping"])
            embedder = g
        except Exception:
            embedder = HashingEmbedding()
    _embedder_name = embedder.name()
    client = chromadb.EphemeralClient()
    col = client.get_or_create_collection("life_docs", embedding_function=embedder, metadata={"hnsw:space": "cosine"})
    docs, metas, ids = [], [], []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        for i, (chunk, meta) in enumerate(chunk_markdown(path.read_text(encoding="utf-8"), path.name)):
            docs.append(chunk)
            metas.append(meta)
            ids.append(f"{path.stem}-{i}")
    if docs and col.count() == 0:
        col.add(documents=docs, metadatas=metas, ids=ids)
    _collection = col
    return col


def search(query: str, k: int = 3) -> list[dict]:
    col = get_collection()
    res = col.query(query_texts=[query], n_results=min(k, max(col.count(), 1)))
    out = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        out.append({"source": meta["source"], "section": doc[:900], "relevance": round(1 - dist, 3)})
    return out


def embedder_name() -> str:
    get_collection()
    return _embedder_name or "unknown"
