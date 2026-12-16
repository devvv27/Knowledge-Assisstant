import numpy as np

from app.citation_engine import best_quote, build_citations, clean_answer, cited_numbers, is_not_found
from app.retrieval import BM25, HybridIndex, tokenize


class FakeEmbedder:
    """Bag-of-words 'embedding' so tests run fast and deterministically."""

    vocab = ["refund", "days", "leave", "annual", "laptop", "encryption", "price", "widget"]

    def embed(self, texts, is_query=False):
        vecs = []
        for t in texts:
            toks = tokenize(t)
            v = np.array([sum(1 for x in toks if x.startswith(w[:5])) for w in self.vocab], dtype=np.float32)
            n = np.linalg.norm(v)
            vecs.append(v / n if n else v)
        return np.vstack(vecs)


def _chunks():
    texts = [
        ("d1", "The refund window is 30 days from purchase.", "Page 2"),
        ("d1", "Welcome to Acme onboarding.", "Page 1"),
        ("d2", "Employees get 24 days of annual leave.", "Section: Leave"),
        ("d2", "Laptops must use full-disk encryption.", "Section: Security"),
        ("d3", "SKU: A-100; Name: Widget Pro; Price: 49.5", "Tab: Products, Row: 2"),
    ]
    emb = FakeEmbedder()
    out = []
    for i, (doc, text, loc) in enumerate(texts):
        out.append(
            {
                "id": f"c{i}", "document_id": doc, "document_name": doc + ".pdf", "chunk_index": i,
                "source_type": "pdf", "text": text, "quote_text": text, "location_type": "page",
                "location_value": loc, "metadata": {}, "embedding": emb.embed([text])[0],
            }
        )
    return out


def _index():
    chunks = _chunks()
    return HybridIndex(FakeEmbedder(), loader=lambda: chunks, revision=lambda: 1)


def test_bm25_prefers_matching_doc():
    bm = BM25([tokenize("refund policy days"), tokenize("laptop encryption")])
    s = bm.scores(tokenize("refund days"), np.array([True, True]))
    assert s[0] > s[1] == 0


def test_hybrid_search_finds_answer_and_respects_selection():
    idx = _index()
    res = idx.search("How many days is the refund window?", ["d1", "d2", "d3"], top_k=3)
    assert res.chunks[0]["location_value"] == "Page 2"
    assert res.confident
    # unselecting d1 must remove its chunks entirely
    res2 = idx.search("How many days is the refund window?", ["d2", "d3"], top_k=3)
    assert all(c["document_id"] != "d1" for c in res2.chunks)


def test_exact_identifier_match_via_keywords():
    res = _index().search("A-100", ["d1", "d2", "d3"], top_k=2)
    assert res.chunks[0]["document_id"] == "d3"


def test_irrelevant_question_is_not_confident():
    res = _index().search("Who won the football world cup?", ["d1", "d2", "d3"], top_k=3)
    assert not res.confident


def test_citation_parsing_and_cleanup():
    answer = "Refunds take 30 days [1]. Leave is 24 days [2, 3]. Bogus [9].\n\nCitations:\n- [1] foo"
    assert cited_numbers(answer, 3) == [1, 2, 3]
    cleaned = clean_answer(answer, 3)
    assert "[9]" not in cleaned and "Citations" not in cleaned
    assert "[2][3]" in cleaned


def test_build_citations_uses_cited_sources_with_best_sentence():
    chunks = _chunks()
    chunk = dict(chunks[0], text="Intro sentence about the company. The refund window is 30 days from purchase. Unrelated footer text.")
    cits = build_citations([chunk, chunks[3]], "Refunds are accepted within 30 days [1].", "What is the refund window?")
    assert len(cits) == 1 and cits[0]["n"] == 1
    assert cits[0]["quote"] == "The refund window is 30 days from purchase."
    assert cits[0]["location"] == "Page 2"


def test_best_quote_trims_long_text():
    q = best_quote("word " * 400, "word")
    assert len(q) <= 330


def test_not_found_detection():
    assert is_not_found("NOT_FOUND")
    assert is_not_found("  **NOT_FOUND**")
    assert not is_not_found("The answer is 5 [1].")


def test_overview_question_detection():
    from app.llm import is_overview_question as ov

    for q in ["hi tell me about this document", "what is this pdf about?", "Summarize the document", "What's it about", "what does the file contain"]:
        assert ov(q), q
    for q in ["explain svm", "what are the ml algorithms in the document", "explain svm in this document", "capital of France"]:
        assert not ov(q), q


def test_best_quote_skips_tiny_ocr_fragments():
    text = "5. K-Means groups unlabelled points into k clusters around centroids. @someone"
    assert best_quote(text, "k-means") == "K-Means groups unlabelled points into k clusters around centroids."
    assert best_quote("5. Something", "zzz")  # still returns something when nothing better exists


def test_page_title_is_attached_to_every_chunk():
    from app.ingestion import Block, blocks_to_chunks

    body = "@handle\nSUPPORT VECTOR MACHINE (SVM)\n" + " ".join(f"Sentence {i} about margins." for i in range(120))
    rows = blocks_to_chunks([Block(body, "page", "Page 7", {"page": 7})])
    assert len(rows) > 1
    assert all(r["metadata"]["title"] == "SUPPORT VECTOR MACHINE (SVM)" for r in rows)
    assert rows[-1]["embed_text"].startswith("SUPPORT VECTOR MACHINE (SVM)\n")


def test_overview_sample_takes_page_starts_in_order():
    chunks = _chunks()
    for i, c in enumerate(chunks):
        c["metadata"] = {"part": 1 if i != 1 else 2}
    idx = HybridIndex(FakeEmbedder(), loader=lambda: chunks, revision=lambda: 1)
    picks = idx.overview_sample(["d1", "d2"], 10)
    assert [c["id"] for c in picks if c["document_id"] == "d1"][0] == "c0"
    assert {c["document_id"] for c in picks} == {"d1", "d2"}


def test_document_wide_question_detection():
    from app.llm import is_document_wide_question as dw

    assert dw("what are the ml algorithms in the document")
    assert dw("list all topics in this pdf")
    assert not dw("explain svm")
    assert not dw("what are the advantages of svm")


def test_intent_detection_replaces_mode_buttons():
    from app.llm import detect_intent as d

    assert d("hi tell me about this document") == "overview"
    assert d("summarize this pdf") == "summary"
    assert d("make notes on random forest") == "summary"
    assert d("what are the ml algorithms in the document") == "list"
    assert d("quiz me on decision trees") == "interview"
    assert d("explain svm") == "ask"


def test_summary_topic_detection():
    from app.main import _has_topic

    assert not _has_topic("summarize this pdf")
    assert _has_topic("summarize svm")
