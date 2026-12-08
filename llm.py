"""
Layer generation LLM - opsional, tanpa dependensi (stdlib urllib).

Provider yang didukung (pilih lewat env RAG_LLM_PROVIDER, atau otomatis):
- gemini : GEMINI_API_KEY,  model default gemini-2.0-flash
- openai : OPENAI_API_KEY,  model default gpt-4o-mini
- ollama : tanpa API key, server lokal di OLLAMA_HOST (default http://localhost:11434),
           model default llama3.1

Kalau tidak ada provider yang tersedia, generate() mengembalikan None dan
pemanggil jatuh ke jawaban ekstraktif (perilaku default project ini).

Contoh:
  GEMINI_API_KEY=...  python3 app.py
  RAG_LLM_PROVIDER=ollama python3 app.py
"""
import json
import os
import urllib.request

PROMPT_TEMPLATE = """Jawab pertanyaan hanya berdasarkan konteks berikut.
Jika konteks tidak memuat jawabannya, katakan tidak tahu. Jawab dalam Bahasa Indonesia, ringkas dan jelas.

Konteks:
{context}

Pertanyaan: {question}

Jawaban:"""


def _post_json(url: str, payload: dict, headers: dict | None = None, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _gemini(prompt: str) -> str:
    key = os.environ["GEMINI_API_KEY"]
    model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    out = _post_json(url, {"contents": [{"parts": [{"text": prompt}]}]})
    return out["candidates"][0]["content"]["parts"][0]["text"]


def _openai(prompt: str) -> str:
    key = os.environ["OPENAI_API_KEY"]
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    out = _post_json("https://api.openai.com/v1/chat/completions",
                     {"model": model, "messages": [{"role": "user", "content": prompt}]},
                     headers={"Authorization": f"Bearer {key}"})
    return out["choices"][0]["message"]["content"]


def _ollama(prompt: str) -> str:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    model = os.environ.get("OLLAMA_MODEL", "llama3.1")
    out = _post_json(f"{host}/api/generate",
                     {"model": model, "prompt": prompt, "stream": False}, timeout=120)
    return out["response"]


_PROVIDERS = {"gemini": ("GEMINI_API_KEY", _gemini),
              "openai": ("OPENAI_API_KEY", _openai),
              "ollama": (None, _ollama)}


def available_provider() -> str | None:
    wanted = os.environ.get("RAG_LLM_PROVIDER", "").lower()
    order = [wanted] if wanted in _PROVIDERS else ["gemini", "openai", "ollama"]
    for name in order:
        env_key, _ = _PROVIDERS[name]
        if env_key is None or os.environ.get(env_key):
            return name
    return None


def generate(context: str, question: str) -> str | None:
    """Hasilkan jawaban generatif, atau None jika tidak ada provider / gagal.
    Kegagalan provider tidak pernah melempar exception ke pemanggil."""
    provider = available_provider()
    if provider is None:
        return None
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    try:
        return _PROVIDERS[provider][1](prompt).strip()
    except Exception:
        return None
