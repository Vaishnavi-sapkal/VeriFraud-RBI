from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CHROMA_PATH = DATA_DIR / "chroma"
COLLECTION_NAME = "rbi_directions"
MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 5  # was 3 — more candidates means draft() has better options to pick from

# Maps PaySim-style fraud categories to richer queries that echo the RBI
# document's own vocabulary (red-flagging, EWS, mule accounts) rather than
# the raw category string, which rarely matches the document's wording directly.
CATEGORY_QUERY_MAP = {
    "account_drained": "red flagging of accounts based on sudden unauthorized withdrawal and unusual digital transaction patterns, early warning signals monitoring",
    "balance_inconsistency": "red flagged account fund transfer to third party mule account pass-through digital banking fraud",
    "flagged_transfer": "high value transfer flagged for fraud risk monitoring under early warning system",
    "reported_fraud": "reporting of fraud incidents to law enforcement agencies and regulatory bodies",
}


def retrieve(category: str) -> list[dict[str, str]]:
    raw_query = category.strip()
    if not raw_query:
        raise ValueError("category must be a non-empty fraud category or query")
    if not CHROMA_PATH.is_dir():
        raise FileNotFoundError(
            "RBI Chroma collection is missing. Run backend/data/build_rbi_collection.py first."
        )

    # use the richer mapped query when available, fall back to raw category otherwise
    query = CATEGORY_QUERY_MAP.get(raw_query, raw_query)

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
