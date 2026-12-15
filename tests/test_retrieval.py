"""Tests for chunking, embeddings, FAISS storage, hybrid retrieval, and benchmark evaluation."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.db import DatabaseManager
from document_processing.loader import load_document
from rag.chunking import chunk_extracted_document
from rag.embeddings import EmbeddingModel
from rag.pipeline import RAGPipeline
from rag.retriever import HybridRetriever
from rag.vector_store import FaissVectorStore


def test_chunking_and_embeddings():
    sample = load_document(
        b"Retrieval-Augmented Generation (RAG) combines dense vector retrieval with a language model.\n\n"
        b"Chunking splits long documents into overlapping passages while preserving page metadata.\n\n"
        b"FAISS computes fast inner-product similarity over normalized embeddings.",
        "rag_notes.txt",
    )
    chunks = chunk_extracted_document(sample, doc_id="doc1", chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 1
    assert all(c.metadata["doc_name"] == "rag_notes.txt" for c in chunks)
    assert all(c.metadata["page_number"] == 1 for c in chunks)

    embedder = EmbeddingModel()
    vecs = embedder.embed_documents([c.text for c in chunks])
    assert vecs.shape == (len(chunks), 384)


def test_faiss_retrieval_metadata_filtering_and_deletion(tmp_path):
    store = FaissVectorStore(store_dir=tmp_path / "vec")
    doc_a = load_document(
        b"TCP uses a three-way handshake (SYN, SYN-ACK, ACK) to establish reliable connections.",
        "networking.txt",
    )
    doc_b = load_document(
        b"Photosynthesis converts light energy into chemical energy inside chloroplasts.",
        "biology.txt",
    )
    chunks_a = chunk_extracted_document(doc_a, doc_id="net_1")
    chunks_b = chunk_extracted_document(doc_b, doc_id="bio_1")
    store.add_chunks(chunks_a + chunks_b)
    assert store.total_chunks == len(chunks_a) + len(chunks_b)

    retriever = HybridRetriever(store)
    res = retriever.retrieve("How does TCP establish reliable connections?", top_k=3)
    assert res["is_relevant"] is True
    assert res["chunks"][0]["metadata"]["doc_name"] == "networking.txt"

    # Metadata filtering
    filtered = retriever.retrieve("reliable connections", top_k=3, doc_ids_filter=["bio_1"])
    assert all(c["metadata"]["doc_id"] == "bio_1" for c in filtered["chunks"])

    # Irrelevant query check
    unrelated = retriever.retrieve("What is the recipe for chocolate lava cake?", top_k=3)
    assert unrelated["is_relevant"] is False

    # Deletion
    removed = store.delete_document("net_1")
    assert removed == len(chunks_a)
    assert store.total_chunks == len(chunks_b)


def test_retrieval_benchmark_dataset(tmp_path):
    """Evaluate Recall@3 and MRR on a small manually verified 5-query benchmark."""
    db = DatabaseManager(db_path=tmp_path / "eval.db")
    store = FaissVectorStore(store_dir=tmp_path / "eval_vec")
    pipeline = RAGPipeline(db=db, vector_store=store)

    corpus = {
        "ml_basics.txt": (
            b"Gradient descent minimizes a loss function by iteratively updating parameters in the opposite direction of the gradient. "
            b"Overfitting occurs when a model memorizes training noise and performs poorly on unseen test data."
        ),
        "nlp_rag.txt": (
            b"Sentence-BERT all-MiniLM-L6-v2 maps sentences into 384-dimensional dense vectors for semantic similarity. "
            b"Hybrid search blends BM25 keyword scores with dense cosine similarity."
        ),
        "dbms_sql.txt": (
            b"ACID properties stand for Atomicity, Consistency, Isolation, and Durability in relational database transactions."
        ),
    }

    for fname, content in corpus.items():
        pipeline.ingest_document(content, fname, save_raw_copy=False)

    benchmark = [
        ("How does gradient descent minimize loss?", "ml_basics.txt"),
        ("What causes overfitting on test data?", "ml_basics.txt"),
        ("What vector dimension does all-MiniLM-L6-v2 output?", "nlp_rag.txt"),
        ("What does hybrid search combine?", "nlp_rag.txt"),
        ("What do ACID properties represent in databases?", "dbms_sql.txt"),
    ]

    hits_at_3 = 0
    mrr_sum = 0.0
    for query, expected_doc in benchmark:
        res = pipeline.retriever.retrieve(query, top_k=3)
        ranked_docs = [c["metadata"]["doc_name"] for c in res["chunks"]]
        if expected_doc in ranked_docs:
            hits_at_3 += 1
            rank = ranked_docs.index(expected_doc) + 1
            mrr_sum += 1.0 / rank

    recall_at_3 = hits_at_3 / len(benchmark)
    mrr = mrr_sum / len(benchmark)
    assert recall_at_3 >= 0.8
    assert mrr >= 0.8


def test_bm25_cache_invalidation_and_citation_page_grounding(tmp_path):
    """Ensure BM25 cache invalidates on delete and citations match exact source pages."""
    db = DatabaseManager(db_path=tmp_path / "cit.db")
    store = FaissVectorStore(store_dir=tmp_path / "cit_vec")
    pipeline = RAGPipeline(db=db, vector_store=store)

    r1 = pipeline.ingest_document(b"Alpha beta gamma quantum entanglement on page one.", "alpha.txt", save_raw_copy=False)
    res1 = pipeline.retriever.retrieve("quantum entanglement", top_k=2)
    assert res1["chunks"][0]["metadata"]["doc_name"] == "alpha.txt"
    assert res1["chunks"][0]["metadata"]["page_number"] == 1
    assert "quantum entanglement" in res1["chunks"][0]["text"]

    pipeline.delete_document(r1.doc_id)
    assert len(pipeline.retriever._bm25_cache) == 0

    pipeline.ingest_document(b"Delta epsilon zeta relational algebra on page one.", "delta.txt", save_raw_copy=False)
    res2 = pipeline.retriever.retrieve("quantum entanglement", top_k=2)
    assert all(c["metadata"]["doc_name"] != "alpha.txt" for c in res2["chunks"])
