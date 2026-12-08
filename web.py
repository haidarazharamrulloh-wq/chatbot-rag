#!/usr/bin/env python3
"""Chatbot RAG - mode web, tanpa dependensi (stdlib http.server).

Jalankan:  python3 web.py
Buka:      http://localhost:8000
"""
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from rag import answer, load_index

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
INDEX = load_index(DATA_DIR)

HTML = """<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8"><title>Chatbot RAG - Masdar</title>
<style>body{font-family:system-ui;max-width:720px;margin:40px auto;padding:0 16px}
#box{border:1px solid #ddd;border-radius:12px;padding:16px;min-height:300px}
.msg{margin:10px 0}.user{text-align:right}.user span{background:#2563eb;color:#fff}
span{display:inline-block;padding:8px 12px;border-radius:12px;background:#f1f5f9;max-width:85%;white-space:pre-wrap;text-align:left}
.src{font-size:12px;color:#64748b;margin-top:4px}input{width:80%;padding:10px}button{padding:10px 16px}</style>
</head><body><h1>Chatbot RAG</h1><p>Tanya apa aja - jawabannya diambil dari dokumen di folder <code>data/</code>.</p>
<div id="box"></div><br>
<input id="q" placeholder="Tulis pertanyaan..." onkeydown="if(event.key==='Enter')send()">
<button onclick="send()">Kirim</button>
<script>
async function send(){const q=document.getElementById('q');const text=q.value.trim();if(!text)return;
const box=document.getElementById('box');box.innerHTML+=`<div class="msg user"><span>${text}</span></div>`;q.value='';
const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:text})});
const d=await r.json();box.innerHTML+=`<div class="msg"><span>${d.answer}</span><div class="src">Sumber: ${d.sources.join(', ')||'-'}</div></div>`;box.scrollTop=box.scrollHeight;}
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML.encode())

    def do_POST(self):
        if self.path != "/ask":
            self.send_response(404); self.end_headers(); return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        result = answer(INDEX, payload.get("question", ""))
        body = json.dumps({"answer": result["answer"], "sources": result["sources"]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"Index siap: {len(INDEX.chunks)} chunk. Server di http://localhost:8000")
    HTTPServer(("localhost", 8000), Handler).serve_forever()
