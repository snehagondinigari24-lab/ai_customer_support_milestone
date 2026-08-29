import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import chromadb
from chromadb.utils import embedding_functions

CHROMA_PATH = "data/vector_store"
COLLECTION_NAME = "support_kb"

# Lightweight ONNX-based embedding function — no torch required
_embedding_fn = embedding_functions.ONNXMiniLM_L6_V2()

_client = chromadb.PersistentClient(path=CHROMA_PATH)


def get_collection():
    return _client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_embedding_fn,
    )


def add_chunks(ids: list[str], documents: list[str], metadatas: list[dict]):
    collection = get_collection()
    collection.add(ids=ids, documents=documents, metadatas=metadatas)


def query(text: str, n_results: int = 5, where: dict | None = None):
    collection = get_collection()
    return collection.query(query_texts=[text], n_results=n_results, where=where)