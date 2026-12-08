"""
Pluggable embedding backend untuk pencarian semantik.

Urutan backend (mode "auto"):
1. sentence-transformers  - embedding semantik beneran (perlu: pip install sentence-transformers)
2. model2vec              - embedding statis ringan (perlu: pip install model2vec)
3. TF-IDF (fallback)      - tanpa dependensi, bagus untuk pencocokan kata kunci

Paksa backend tertentu dengan env RAG_EMBEDDINGS=tfidf|model2vec|sentence-transformers
atau parameter backend= saat load_index().

Hasil embedding dicari dengan FAISS jika terinstall (pip install faiss-cpu),
kalau tidak, pencarian memakai numpy / cosine manual - hasil akhirnya sama.
"""
import os

import numpy as np


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)


class Model2VecEmbedder:
    name = "model2vec"

    def __init__(self, model: str = "minishlab/potion-base-8M"):
        from model2vec import StaticModel
        self.model = StaticModel.from_pretrained(model)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.asarray(self.model.encode(texts), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.where(norms == 0, 1, norms)


def get_embedder(backend: str = "auto"):
    """Kembalikan embedder semantik, atau None jika tidak ada yang terinstall
    (pemanggil lalu jatuh ke TF-IDF)."""
    wanted = (os.environ.get("RAG_EMBEDDINGS") or backend).lower()
    candidates = []
    if wanted == "auto":
        candidates = ["sentence-transformers", "model2vec"]
    elif wanted in ("sentence-transformers", "model2vec"):
        candidates = [wanted]
    elif wanted == "tfidf":
        return None
    else:
        raise ValueError(f"Backend embedding tidak dikenal: {wanted}")

    for name in candidates:
        try:
            return SentenceTransformerEmbedder() if name == "sentence-transformers" else Model2VecEmbedder()
        except ImportError:
            continue
    return None


class SemanticIndex:
    """Index chunk dengan embedding semantik + pencarian FAISS / numpy."""

    def __init__(self, chunks: list[dict], embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = embedder.encode([c["text"] for c in chunks])
        self.faiss_index = None
        try:
            import faiss
            self.faiss_index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.faiss_index.add(self.vectors)
        except ImportError:
            pass  # fallback ke numpy di search()

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        qvec = self.embedder.encode([query])
        if self.faiss_index is not None:
            scores, idxs = self.faiss_index.search(qvec, top_k)
            pairs = [(float(scores[0][i]), int(idxs[0][i])) for i in range(len(idxs[0])) if idxs[0][i] >= 0]
        else:
            sims = (self.vectors @ qvec[0])
            order = np.argsort(-sims)[:top_k]
            pairs = [(float(sims[i]), int(i)) for i in order]
        return [{"score": score, "text": self.chunks[i]["text"],
                 "source": self.chunks[i]["source"]}
                for score, i in pairs if score > 0.15]
