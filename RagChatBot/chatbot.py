"""
chatbot.py
----------
Loads the index built by ingest.py, then runs an interactive command-line
chat loop: embed the user's question, retrieve the most similar chunks,
and ask Claude to answer using only that retrieved context.

Usage
-----
python chatbot.py
python chatbot.py --index index --top-k 4 --model claude-sonnet-5
"""

import argparse
import json
import os
import sys

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

try:
    import anthropic
except ImportError:
    sys.exit("Please install dependencies first: pip install -r requirements.txt")

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the
context passages provided below. If the answer isn't contained in the context,
say you don't know rather than guessing. Keep answers concise. When useful, mention
which passage(s) you drew on by their [number].
"""


def load_index(index_dir: str):
    emb_path = os.path.join(index_dir, "embeddings.npy")
    chunks_path = os.path.join(index_dir, "chunks.jsonl")
    config_path = os.path.join(index_dir, "config.json")

    for p in (emb_path, chunks_path, config_path):
        if not os.path.exists(p):
            sys.exit(f"Index file missing: {p}\nDid you run ingest.py first?")

    embeddings = np.load(emb_path)
    chunks = []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    with open(config_path) as f:
        config = json.load(f)

    return embeddings, chunks, config


def retrieve(query: str, model, embeddings, chunks, top_k: int):
    query_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    # embeddings are already normalized, so dot product == cosine similarity
    scores = embeddings @ query_vec[0]
    top_idx = np.argsort(-scores)[:top_k]
    return [(chunks[i]["text"], float(scores[i])) for i in top_idx]


def build_prompt(query: str, passages):
    context = "\n\n".join(f"[{i+1}] {text}" for i, (text, _score) in enumerate(passages))
    return f"Context passages:\n\n{context}\n\nQuestion: {query}"


def main():
    parser = argparse.ArgumentParser(description="Chat with your dataset using retrieval-augmented generation.")
    parser.add_argument("--index", default="index", help="Directory containing the index built by ingest.py")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve per question")
    parser.add_argument("--model", default="claude-sonnet-5", help="Anthropic model to use for generation")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY not set. Copy .env.example to .env and add your key.")

    embeddings, chunks, config = load_index(args.index)
    print(f"[chatbot] Loaded {len(chunks)} chunks from '{args.index}/'.")

    embed_model = SentenceTransformer(config["embedding_model"])
    client = anthropic.Anthropic()

    print("[chatbot] Ready. Type a question, or 'quit' to exit.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit"}:
            print("Bye!")
            break

        passages = retrieve(query, embed_model, embeddings, chunks, args.top_k)
        user_prompt = build_prompt(query, passages)

        response = client.messages.create(
            model=args.model,
            max_tokens=500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        answer = "".join(block.text for block in response.content if block.type == "text")

        print(f"\nClaude: {answer}\n")
        print("  Sources used:")
        for i, (text, score) in enumerate(passages):
            preview = text[:100].replace("\n", " ")
            print(f"   [{i+1}] (score {score:.2f}) {preview}...")
        print()


if __name__ == "__main__":
    main()