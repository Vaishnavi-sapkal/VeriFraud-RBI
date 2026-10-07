
import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


DATA_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = DATA_DIR / "rbi_fraud_chunks.jsonl"
CHROMA_PATH = DATA_DIR / "chroma"
COLLECTION_NAME = "rbi_directions"
MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(f"Create chunks before indexing: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def build_collection() -> chromadb.Collection:
    """Create/update the on-disk collection without re-embedding known chunks."""
    chunks = load_chunks()
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    embedding_function = SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"description": "RBI fraud directions: detection, red flags, and reporting"},
    )

    ids = [str(chunk["chunk_id"]) for chunk in chunks]
    existing = set(collection.get(ids=ids, include=[])["ids"])
    new_chunks = [chunk for chunk in chunks if str(chunk["chunk_id"]) not in existing]

    if new_chunks:
        collection.add(
            ids=[str(chunk["chunk_id"]) for chunk in new_chunks],
            documents=[str(chunk["text"]) for chunk in new_chunks],
            metadatas=[
                {
                    "citation": str(chunk["citation"]),
                    "chapter": str(chunk["chapter"]),
                    "section": str(chunk["section"]),
                    "page": int(chunk["page"]),
                    "word_count": int(chunk["word_count"]),
                }
                for chunk in new_chunks
            ],
        )

    print(
        f"Collection '{COLLECTION_NAME}' contains {collection.count()} chunks "
        f"at {CHROMA_PATH} ({len(new_chunks)} newly embedded)."
    )
    return collection


if __name__ == "__main__":
    build_collection()
