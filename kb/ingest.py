import uuid
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from kb.store import add_chunks, query as vector_query

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)


def extract_text_from_pdf(file_path: str) -> list[dict]:
    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page_number": i, "text": text})
    return pages


def extract_text_from_txt(file_path: str) -> list[dict]:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return [{"page_number": 1, "text": text}]


def ingest_document(file_path: str, doc_name: str, doc_type: str = "support_doc"):
    if file_path.lower().endswith(".pdf"):
        pages = extract_text_from_pdf(file_path)
    else:
        pages = extract_text_from_txt(file_path)

    ids, documents, metadatas = [], [], []
    for page in pages:
        chunks = splitter.split_text(page["text"])
        for chunk_idx, chunk in enumerate(chunks):
            ids.append(str(uuid.uuid4()))
            documents.append(chunk)
            metadatas.append({
                "doc_name": doc_name,
                "doc_type": doc_type,
                "page_number": page["page_number"],
                "chunk_index": chunk_idx,
            })

    if documents:
        add_chunks(ids=ids, documents=documents, metadatas=metadatas)

    return {"doc_name": doc_name, "chunks_ingested": len(documents)}


def retrieve_relevant_chunks(query_text: str, top_k: int = 5, doc_type: str | None = None):
    where = {"doc_type": doc_type} if doc_type else None
    results = vector_query(query_text, n_results=top_k, where=where)

    output = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, distances):
        output.append({
            "text": doc,
            "source": meta.get("doc_name"),
            "page_number": meta.get("page_number"),
            "doc_type": meta.get("doc_type"),
            "relevance_score": round(1 - dist, 4),
        })
    return output