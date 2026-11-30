from slmlab.rag import Document, Retriever, build_context, tokenize

DOCS = [
    Document("a1", "Alice's notes: the deployment window is Tuesday.", session="alice"),
    Document("b1", "Bob's notes: the deployment window is Friday.", session="bob"),
    Document("g1", "Company policy: GPU drivers update on the first Monday.", session="global"),
]


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is THE deployment-window?") == ["deployment", "window"]


def test_scoped_search_only_returns_own_session_and_global():
    hits = Retriever(DOCS).search("deployment window", session="alice")
    assert [h.doc.doc_id for h in hits] == ["a1"]


def test_unscoped_search_mixes_sessions():
    ids = {h.doc.doc_id for h in Retriever(DOCS).search("deployment window", session=None)}
    assert ids == {"a1", "b1"}


def test_global_documents_are_visible_to_every_session():
    hits = Retriever(DOCS).search("GPU drivers update", session="bob")
    assert [h.doc.doc_id for h in hits] == ["g1"]


def test_weak_matches_are_gated_out():
    assert Retriever(DOCS).search("budget code for marketing", session="alice") == []


def test_no_match_context_tells_model_to_say_it_does_not_know():
    assert "don't know" in build_context([])


def test_empty_corpus_and_empty_query_are_safe():
    assert Retriever([]).search("anything") == []
    assert Retriever(DOCS).search("the of and") == []
