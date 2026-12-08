#!/usr/bin/env python3
"""Chatbot RAG - mode CLI.

Pakai:
  python3 app.py                  # mode chat interaktif
  python3 app.py --ask "apa itu RAG?"   # tanya sekali, langsung jawab
"""
import argparse
import os
import sys

from rag import answer, load_index

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def main():
    parser = argparse.ArgumentParser(description="Chatbot RAG sederhana")
    parser.add_argument("--ask", type=str, help="Tanya sekali dan keluar")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    print("Memuat dokumen dari data/ ...")
    index = load_index(DATA_DIR)
    print(f"Siap: {len(index.chunks)} chunk ter-index. "
          f"Retrieval: {getattr(index, 'backend', 'tfidf')}\n")

    def respond(question: str):
        result = answer(index, question, top_k=args.top_k)
        print(f"\nBot: {result['answer']}")
        if result["sources"]:
            print(f"\nSumber: {', '.join(result['sources'])}  |  Mode: {result.get('mode', '-')}")
        print()

    if args.ask:
        respond(args.ask)
        return

    print("Ketik pertanyaan (atau 'exit' untuk keluar).")
    while True:
        try:
            question = input("Kamu: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSampai jumpa!")
            break
        if question.lower() in {"exit", "quit", "keluar"}:
            print("Sampai jumpa!")
            break
        if question:
            respond(question)


if __name__ == "__main__":
    sys.exit(main())
