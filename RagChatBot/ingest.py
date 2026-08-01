"""
ingest.py
---------
Reads a CSV dataset, splits the text into small chunks, embeds every chunk
with a local sentence-transformers model, and saves the result to disk as
a tiny vector index (a .npy file of embeddings + a .jsonl file of metadata).

Usage examples
--------------
# Let the script guess which column holds the text
python ingest.py --csv data/my_dataset.csv

# Tell it explicitly (recommended once you've looked at your CSV's columns)
python ingest.py --csv data/faq.csv --text-column answer

# Combine two columns (e.g. a question + answer FAQ dataset)
python ingest.py --csv data/faq.csv --question-column question --answer-column answer
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

CANDIDATE_TEXT_COLUMNS = [
    "text", "content", "answer", "description", "plot", "body",
    "abstract", "summary", "review", "article", "passage",
]

EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # small (~80MB), fast, runs on CPU


def guess_text_column(df: pd.DataFrame) -> str:
    """Best-effort guess at which column holds the main text."""
    lower_cols = {c.lower(): c for c in df.columns}
    for candidate in CANDIDATE_TEXT_COLUMNS:
        if candidate in lower_cols:
            return lower_cols[candidate]

    # Fall back to the object/string column with the longest average length
    string_cols = df.select_dtypes(include="object").columns
    if len(string_cols) == 0:
        raise ValueError(
            "Could not find a text column automatically. "
            "Please pass --text-column (or --question-column/--answer-column) explicitly."
        )
    avg_lengths = {c: df[c].astype(str).str.len().mean() for c in string_cols}
    best = max(avg_lengths, key=avg_lengths.get)
    print(f"[ingest] Guessed text column: '{best}' (no standard column name found)")
    return best


def chunk_text(text: str, chunk_words: int = 120, overlap_words: int = 20):
    """Split text into overlapping chunks, measured in words."""
    words = text.split()
    if len(words) <= chunk_words:
        return [text.strip()]

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_words
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_words - overlap_words
    return chunks


def build_documents(df: pd.DataFrame, args) -> list[str]:
    """Turn each row of the dataframe into one text string per row."""
    docs = []

    if args.question_column and args.answer_column:
        for _, row in df.iterrows():
            q = str(row[args.question_column]).strip()
            a = str(row[args.answer_column]).strip()
            docs.append(f"Q: {q}\nA: {a}")
    else:
        text_col = args.text_column or guess_text_column(df)
        for _, row in df.iterrows():
            docs.append(str(row[text_col]).strip())

    return docs


def main():
    parser = argparse.ArgumentParser(description="Build a small local RAG index from a CSV file.")
    parser.add_argument("--csv", required=True, help="Path to the dataset CSV file")
    parser.add_argument("--text-column", default=None, help="Column containing the text to index")
    parser.add_argument("--question-column", default=None, help="Question column (for Q&A style datasets)")
    parser.add_argument("--answer-column", default=None, help="Answer column (for Q&A style datasets)")
    parser.add_argument("--chunk-words", type=int, default=120, help="Words per chunk")
    parser.add_argument("--overlap-words", type=int, default=20, help="Word overlap between chunks")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap on number of rows (useful for quick tests)")
    parser.add_argument("--out", default="index", help="Output directory for the index")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        sys.exit(f"[ingest] File not found: {args.csv}")

    print(f"[ingest] Loading {args.csv} ...")
    df = pd.read_csv(args.csv)
    if args.max_rows:
        df = df.head(args.max_rows)
    df = df.dropna(how="all")
    print(f"[ingest] Loaded {len(df)} rows. Columns: {list(df.columns)}")

    row_docs = build_documents(df, args)

    # Chunk every row's text, keeping track of which row each chunk came from
    chunks = []
    for row_idx, doc in enumerate(row_docs):
        for piece in chunk_text(doc, args.chunk_words, args.overlap_words):
            chunks.append({"row": row_idx, "text": piece})

    if not chunks:
        sys.exit("[ingest] No text found to index. Check your column arguments.")

    print(f"[ingest] Created {len(chunks)} chunks from {len(df)} rows.")

    print(f"[ingest] Loading embedding model '{EMBEDDING_MODEL}' (first run downloads it, ~80MB)...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("[ingest] Embedding chunks...")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # so cosine similarity == dot product
    ).astype("float32")

    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "embeddings.npy"), embeddings)
    with open(os.path.join(args.out, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"embedding_model": EMBEDDING_MODEL}, f)

    print(f"[ingest] Done. Index saved to '{args.out}/' "
          f"({embeddings.shape[0]} vectors, dim={embeddings.shape[1]}).")


if __name__ == "__main__":
    main()