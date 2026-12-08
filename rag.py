"""
Core RAG engine - tanpa dependensi eksternal (pure Python).

Pipeline:
1. Load dokumen (.txt / .md) dari folder data/
2. Chunking: potong dokumen jadi potongan kecil dengan overlap
3. Indexing: TF-IDF untuk setiap chunk
4. Retrieval: cosine similarity antara query dan chunk
5. Generation: jawaban ekstraktif dari chunk paling relevan + sitasi sumber

Layer generation ini bisa diganti LLM beneran (OpenAI, dll) - lihat README.
"""
import math
import os
import re
from collections import Counter, defaultdict

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "adalah", "itu",
    "ini", "atau", "pada", "dalam", "tidak", "akan", "juga", "saya", "aku",
    "kamu", "apa", "bagaimana", "gimana", "kenapa", "mengapa", "apakah",
    "bisa", "ada", "oleh", "sebagai", "telah", "sudah", "belum", "agar",
    "ya", "sih", "dong", "nih", "the", "a", "an", "is", "of", "to", "in",
    "and", "or", "for", "what", "how", "why",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS_ID and len(t) > 1]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Potong teks berdasarkan paragraf, lalu gabung sampai ~chunk_size karakter."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current = f"{current}\n{para}" if current else para
        else:
            if current:
                chunks.append(current)
            # paragraf kepanjangan: potong paksa dengan overlap
            while len(para) > chunk_size:
                chunks.append(para[:chunk_size])
                para = para[chunk_size - overlap:]
            current = para
    if current:
        chunks.append(current)
    return chunks


class TfidfIndex:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks  # [{"text": str, "source": str}]
        self.doc_tokens = [tokenize(c["text"]) for c in chunks]
        n = len(chunks)
        df = defaultdict(int)
        for tokens in self.doc_tokens:
            for tok in set(tokens):
                df[tok] += 1
        self.idf = {tok: math.log((n + 1) / (count + 1)) + 1 for tok, count in df.items()}
        self.vectors = [self._vectorize(tokens) for tokens in self.doc_tokens]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        return {tok: (cnt / len(tokens)) * self.idf.get(tok, 1.0)
                for tok, cnt in counts.items()}

    @staticmethod
    def _cosine(a: dict, b: dict) -> float:
        if not a or not b:
            return 0.0
        dot = sum(val * b.get(tok, 0.0) for tok, val in a.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        qvec = self._vectorize(tokenize(query))
        scored = [
            {"score": self._cosine(qvec, vec), "text": self.chunks[i]["text"],
             "source": self.chunks[i]["source"]}
            for i, vec in enumerate(self.vectors)
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)
        return [s for s in scored[:top_k] if s["score"] > 0.02]


def load_index(data_dir: str, backend: str = "auto"):
    """Load dokumen dan bangun index. Jika backend embedding semantik
    (sentence-transformers / model2vec) terinstall, pakai SemanticIndex
    (+ FAISS bila ada); kalau tidak, pakai TfidfIndex."""
    chunks = []
    for fname in sorted(os.listdir(data_dir)):
        if fname.endswith((".txt", ".md")):
            with open(os.path.join(data_dir, fname), encoding="utf-8") as f:
                for piece in chunk_text(f.read()):
                    chunks.append({"text": piece, "source": fname})
    if not chunks:
        raise ValueError(f"Tidak ada dokumen .txt/.md di {data_dir}")
    from embeddings import SemanticIndex, get_embedder
    embedder = get_embedder(backend)
    if embedder is not None:
        index = SemanticIndex(chunks, embedder)
        index.backend = embedder.name
        return index
    index = TfidfIndex(chunks)
    index.backend = "tfidf"
    return index


def answer(index, question: str, top_k: int = 3, use_llm: bool = True) -> dict:
    """Retrieval + generation. Jika LLM tersedia (lihat llm.py, diatur lewat
    env seperti GEMINI_API_KEY), jawaban digenerate LLM dari konteks hasil
    retrieval; kalau tidak, jawaban ekstraktif dari chunk terpilih."""
    results = index.search(question, top_k=top_k)
    if not results:
        return {"answer": "Maaf, aku tidak menemukan info yang relevan di dokumen. "
                          "Coba tanya dengan kata kunci lain, atau tambahkan dokumen ke folder data/.",
                "sources": [], "mode": "none"}
    context = "\n\n".join(r["text"] for r in results)
    sources = sorted({r["source"] for r in results})
    if use_llm:
        import llm
        generated = llm.generate(context, question)
        if generated:
            return {"answer": generated, "sources": sources,
                    "results": results, "mode": f"llm:{llm.available_provider()}"}
    return {
        "answer": f"Berdasarkan dokumen yang aku punya:\n\n{context}",
        "sources": sources,
        "results": results,
        "mode": "extractive",
    }
