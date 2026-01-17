import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = "BV_chunks.jsonl"
OUT_EMB = "bv_chunk_emb.npy"
OUT_INDEX = "bv_faiss.index"
OUT_META = "bv_chunks_meta.json"

# Strong retrieval model; good default.
# Alternative: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DENSE_MODEL = "intfloat/multilingual-e5-base"

def load_chunks(path: str):
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks

def main():
    chunks = load_chunks(CHUNKS_PATH)

    # Prepare passage texts (E5 works best with prefixes)
    passages = ["passage: " + ch["text"] for ch in chunks]

    model = SentenceTransformer(DENSE_MODEL)
    emb = model.encode(
        passages,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,  # IMPORTANT for cosine similarity
        show_progress_bar=True
    ).astype("float32")

    # FAISS index for cosine similarity via inner product (since normalized)
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    # Persist
    np.save(OUT_EMB, emb)
    faiss.write_index(index, OUT_INDEX)

    # Persist metadata in the same order as embeddings/index ids
    meta = [
        {
            "article_id": ch.get("article_id", ""),
            "article_num": ch.get("article_num", ""),
            "heading": ch.get("heading", ""),
            "unit_start": ch.get("unit_start", -1),
            "unit_end": ch.get("unit_end", -1),
            "text": ch.get("text", ""),
        }
        for ch in chunks
    ]
    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Built FAISS index for {len(chunks)} chunks.")
    print(f"Wrote: {OUT_INDEX}, {OUT_EMB}, {OUT_META}")

if __name__ == "__main__":
    main()
