import os
import streamlit as st
from models.session import SessionCreateRequest, InteractionMode
from services import session_service
from kb.ingest import ingest_document, retrieve_relevant_chunks

st.set_page_config(page_title="AI Coaching Assistant - Milestone 1", layout="wide")

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

tab1, tab2, tab3 = st.tabs(["Session Config", "Upload Knowledge Base", "Search Knowledge Base"])

# --- Tab 1: Session Configuration ---
with tab1:
    st.header("Create Session")
    mode = st.selectbox("Interaction Mode", [m.value for m in InteractionMode])
    product_context = st.text_input("Product Context", "Broadband billing support")
    customer_scenario = st.text_area("Customer Scenario", "Customer disputing overcharge, frustrated")
    agent_name = st.text_input("Agent Name (optional)")

    if st.button("Create Session"):
        payload = SessionCreateRequest(
            mode=mode,
            product_context=product_context,
            customer_scenario=customer_scenario,
            agent_name=agent_name or None,
        )
        session = session_service.create_session(payload)
        st.session_state["last_session"] = session
        st.success(f"Session created: {session.session_id}")
        st.json(session.model_dump())

    st.divider()
    st.subheader("All Sessions")
    sessions = session_service.list_sessions()
    if sessions:
        st.table([s.model_dump() for s in sessions])
    else:
        st.info("No sessions yet.")

# --- Tab 2: Upload Documents ---
with tab2:
    st.header("Upload FAQ / Support Doc / Policy")
    doc_type = st.selectbox("Document Type", ["faq", "support_doc", "policy"])
    uploaded_file = st.file_uploader("Choose a file", type=["pdf", "txt"])

    if uploaded_file and st.button("Ingest Document"):
        dest_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        with open(dest_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("Chunking, embedding, and storing..."):
            result = ingest_document(dest_path, doc_name=uploaded_file.name, doc_type=doc_type)
        st.success(f"Ingested {result['chunks_ingested']} chunks from {result['doc_name']}")

# --- Tab 3: Search ---
with tab3:
    st.header("Search Knowledge Base")
    query_text = st.text_input("Search query", "billing dispute")
    top_k = st.slider("Number of results", 1, 10, 3)
    doc_type_filter = st.selectbox("Filter by doc type (optional)", ["", "faq", "support_doc", "policy"])
    relevance_threshold = st.slider(
        "Minimum relevance score", 0.0, 1.0, 0.35, 0.05,
        help="Results below this score are treated as not relevant enough to answer from."
    )

    if st.button("Search"):
        results = retrieve_relevant_chunks(
            query_text, top_k=top_k, doc_type=doc_type_filter or None
        )

        relevant_results = [r for r in results if r["relevance_score"] >= relevance_threshold]

        if not relevant_results:
            st.error("**Answer not found.** No content in the knowledge base meets the relevance threshold for this query.")
        else:
            st.success(f"Found {len(relevant_results)} relevant chunk(s)")
            for i, r in enumerate(relevant_results, start=1):
                with st.container(border=True):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**Result {i}** — `{r['source']}` (page {r['page_number']})")
                    with col2:
                        st.metric("Relevance", f"{r['relevance_score']:.3f}")
                    st.write(r["text"])
                    st.caption(f"doc_type: {r['doc_type']}")

        with st.expander("Retrieval details (chunking & embedding metadata)"):
            st.markdown(f"""
            - **Embedding model:** ONNX MiniLM-L6-v2 (local, 384-dim)
            - **Chunk size:** 800 chars, overlap 100 chars
            - **Vector store:** Chroma (persistent, cosine similarity)
            - **Relevance threshold applied:** {relevance_threshold}
            """)
            st.table([
                {
                    "source": r["source"],
                    "page": r["page_number"],
                    "doc_type": r["doc_type"],
                    "score": round(r["relevance_score"], 4),
                    "passed_threshold": r["relevance_score"] >= relevance_threshold,
                }
                for r in results
            ])