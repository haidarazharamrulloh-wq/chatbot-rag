# Chatbot RAG — Portfolio Project

Chatbot tanya-jawab yang menjawab **dari dokumen kamu sendiri** dengan teknik
RAG (Retrieval-Augmented Generation). Dibangun murni dengan Python standar
(tanpa dependensi), jadi langsung bisa jalan di mana saja.

## Cara jalanin

```bash
# Mode chat di terminal
python3 app.py

# Tanya sekali
python3 app.py --ask "apa itu RAG?"

# Mode web (buka http://localhost:8000)
python3 web.py
```

## Ganti / tambah pengetahuan

Taruh file `.txt` atau `.md` apa pun ke folder `data/`, lalu jalankan ulang.
Bot otomatis meng-index ulang semua dokumen di sana.

Dokumen contoh yang sudah ada:
- `01_apa_itu_rag.md` — penjelasan RAG
- `02_roadmap_belajar_ai.md` — roadmap belajar AI
- `03_tips_lamaran_junior_ai.md` — tips lamaran junior AI

## Cara kerja

```
Dokumen -> Chunking -> Index (TF-IDF / embedding semantik) -> Retrieval
                                              |
Pertanyaan -----------------------------------+-> Generation (LLM / ekstraktif)
                                                  -> Jawaban + sitasi sumber
```

1. **Chunking** (`rag.py: chunk_text`) — dokumen dipecah per paragraf.
2. **Indexing** — TF-IDF secara default; embedding semantik jika terinstall (lihat bawah).
3. **Retrieval** — cosine similarity (numpy / FAISS), diambil top-3 chunk.
4. **Generation** — LLM jika API key tersedia, kalau tidak jawaban ekstraktif.

## Upgrade 1: Embedding semantik + FAISS

```bash
pip install -r requirements-optional.txt
```

Setelah itu retrieval otomatis memakai `sentence-transformers`
(model multilingual, cocok untuk Bahasa Indonesia) dan pencarian vektor
FAISS bila tersedia. Atur lewat env `RAG_EMBEDDINGS=auto|tfidf|sentence-transformers|model2vec`.
Tanpa install apa pun, sistem jatuh ke TF-IDF dan tetap jalan.

## Upgrade 2: Generation dengan LLM beneran

Salin `.env.example`, isi salah satu API key, lalu jalankan seperti biasa:

```bash
export GEMINI_API_KEY=...     # Gemini (Google AI Studio)
# atau OPENAI_API_KEY=...     # OpenAI
# atau jalankan Ollama lokal, tanpa API key
python3 app.py --ask "apa itu RAG?"
```

Provider dipilih lewat `RAG_LLM_PROVIDER=gemini|openai|ollama`.
Kalau tidak ada provider yang tersedia / gagal, jawaban otomatis
kembali ke mode ekstraktif — chatbot tidak pernah crash gara-gara LLM.

## Struktur

```
chatbot-rag/
├── app.py          # CLI chat
├── web.py          # Web chat (stdlib, port 8000)
├── rag.py          # Mesin RAG: chunking, indexing, retrieval, answer
├── embeddings.py   # Backend embedding semantik + FAISS, fallback TF-IDF
├── llm.py          # Generation: Gemini / OpenAI / Ollama, fallback ekstraktif
├── data/           # Dokumen pengetahuan (.txt / .md)
├── requirements.txt
├── requirements-optional.txt
└── README.md
```

## Push ke GitHub (portfolio)

```bash
git remote add origin https://github.com/<username>/chatbot-rag.git
git branch -M main
git push -u origin main
```

Ganti `<username>` dengan username GitHub-mu. Repo harus dibuat dulu di
github.com/new (kosong, tanpa README awal) sebelum push pertama.
