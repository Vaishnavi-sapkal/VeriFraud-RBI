from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CHROMA_PATH = DATA_DIR / "chroma"
COLLECTION_NAME = "rbi_directions"
MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 3


def retrieve(category: str) -> list[dict[str, str]]:
    query = category.strip()
    if not query:
        raise ValueError("category must be a non-empty fraud category or query")
    if not CHROMA_PATH.is_dir():
        raise FileNotFoundError(
            "RBI Chroma collection is missing. Run backend/data/build_rbi_collection.py first."
        )

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    embedding_function = SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )
    results = collection.query(
        query_texts=[query],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas"],
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    return [
        {"text": document, "citation": metadata["citation"]}
        for document, metadata in zip(documents, metadatas, strict=True)
    ]
