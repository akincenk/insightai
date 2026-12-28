from app.pdf_utils import chunk_pages
from app.vector_store import VectorStore, bm25_rank, rrf
from eval.metrics import mrr, recall_at
from tests.conftest import fake_embed


def test_chunk_pages_keeps_page_numbers_and_skips_empty_pages():
    chunks = chunk_pages(["alpha beta", "", "gamma"], size=200, overlap=40)
    assert chunks == [("alpha beta", 1), ("gamma", 3)]


def test_bm25_finds_exact_codes_that_embeddings_blur():
    texts = [
        "fill in form RX-17 for damaged pallets",
        "the returns desk opens at nine",
        "pallets are stacked by height",
    ]
    assert bm25_rank("RX-17", texts)[0] == 0


def test_rrf_rewards_items_both_rankings_agree_on():
    assert set(rrf([[2, 0, 1], [0, 2, 1]])[:2]) == {0, 2}
    assert rrf([[1, 0], [1, 2]])[0] == 1


def test_hybrid_search_returns_source_page_and_modes_differ():
    store = VectorStore()
    texts = ["python is a snake", "coffee is a bean drink", "error code E-42 means the language server stopped"]
    store.add(texts, fake_embed(texts), source="doc.pdf", pages=[1, 2, 3])
    hits = store.hybrid_search("E-42", fake_embed(["E-42"])[0], k=2)
    assert hits[0][:3] == (texts[2], "doc.pdf", 3)
    vec = store.hybrid_search("snake", fake_embed(["snake"])[0], k=1, mode="vector")
    assert vec[0][2] == 1


def test_metrics():
    ranks = [1, 2, None, 1]  # rank of the gold chunk per question, None = not found
    assert recall_at(ranks, 1) == 0.5 and recall_at(ranks, 3) == 0.75
    assert abs(mrr(ranks) - (1 + 0.5 + 0 + 1) / 4) < 1e-9


def test_keyword_mode_returns_nothing_when_no_word_matches():
    store = VectorStore()
    store.add(["coffee is a bean drink"], fake_embed(["coffee is a bean drink"]), source="d.pdf", pages=[1])
    assert store.hybrid_search("zebra", fake_embed(["zebra"])[0], mode="keyword") == []


def test_eval_harness_runs_offline_and_scores_every_mode():
    from eval.run import MODES, evaluate, table

    report = evaluate(fake_embed)
    assert set(report) == set(MODES)
    assert all(0 <= r["MRR"] <= 1 for r in report.values())
    assert report["keyword"]["MRR"] > 0  # exact codes such as RX-17 must be found by BM25
    assert table(report).startswith("| Mode |")


def test_common_words_never_count_as_keyword_matches():
    # "can I ... a ... the" must not make every chunk a keyword hit and push the vector winner out
    texts = ["the dock opens at six", "a pallet can be stacked", "customers may return unused items within 30 days"]
    assert bm25_rank("Can I give back a product?", texts) == []


def test_the_code_set_is_well_formed_and_runs_offline():
    import json
    from pathlib import Path

    from eval.run import evaluate

    here = Path(__file__).parent.parent / "eval"
    docs = json.loads((here / "corpus_codes.json").read_text())["documents"]
    pages = {(d["source"], i) for d in docs for i in range(1, len(d["pages"]) + 1)}
    questions = json.loads((here / "questions_codes.json").read_text())
    assert len(questions) == 30 and all((q["source"], q["page"]) in pages for q in questions)
    assert set(evaluate(fake_embed, name="codes")) == {"keyword", "vector", "hybrid"}


def test_answer_grading():
    from eval.answers import abstained, cited, grade

    item = {"source": "a.pdf", "page": 2, "facts": [["rx-17"], ["two percent", "2%"]]}
    hits = [("x", "b.pdf", 1, 0.9), ("y", "a.pdf", 2, 0.8)]
    g = grade(item, "Fill in form RX-17 when it differs by 2% [2][1].", hits)
    assert g["correct"] and g["cited"] and g["gold_citations"] == 1 and g["citations"] == 2 and g["retrieved_gold"]
    assert not grade(item, "Use form RX-17.", hits)["correct"]
    assert abstained("I couldn’t find that in the documents.") and not abstained("Wear safety boots [1].")
    assert cited("a [1] b [2][3]") == [1, 2, 3]
    assert grade(None, "The documents do not contain this.", hits) == {"abstained": True, "citations": 0}


def test_a_repeated_citation_counts_once_and_supporting_pages_are_right():
    from eval.answers import grade

    hits = [("x", "a.pdf", 1, 0.9), ("y", "a.pdf", 2, 0.8), ("z", "b.pdf", 1, 0.7)]
    item = {"source": "a.pdf", "page": 2, "facts": [["hold"]]}
    text = "Range [1]. Put it on hold [2], tell quality [2], done [2]. Aside [3][9]."
    g = grade(item, text, hits)
    assert (g["citations"], g["gold_citations"]) == (4, 1)  # [9] does not exist: counted, never right
    g = grade({**item, "supporting": [["a.pdf", 1]]}, text, hits)
    assert (g["citations"], g["gold_citations"]) == (4, 2)
    # a supporting page alone does not count as finding the answer page
    assert not grade({**item, "supporting": [["a.pdf", 1]]}, text, hits[:1])["retrieved_gold"]


def test_stored_answer_runs_match_the_current_grading():
    # 2026-12-28 definition of citation precision: 31 / 32 for the stored vector run (0.944 with repeats counted)
    import json
    from pathlib import Path

    from eval.answers import grade, summarise

    here = Path(__file__).parent.parent / "eval"
    data = json.loads((here / "answers.json").read_text())
    pages = {(d["source"], i) for d in json.loads((here / "corpus.json").read_text())["documents"]
             for i in range(1, len(d["pages"]) + 1)}  # fmt: skip
    items = {it["q"]: it for it in data["answerable"]}
    assert all((s, p) in pages for it in items.values() for s, p in it.get("supporting", []))
    for name in ("answers-vector.json", "answers-vector-rerank.json"):
        run = json.loads((here / "results" / name).read_text())
        for r in run["rows"]:
            got = grade(items.get(r["q"]), r["answer"], [("", s, p, 0.0) for s, p in r["pages"]])
            assert got == {k: r[k] for k in got}, r["q"]
        assert run["summary"].items() >= summarise(run["rows"]).items()
        if name == "answers-vector.json":
            assert run["summary"]["citation_precision"] >= 0.949  # 0.969 minus the 0.02 tolerance


def test_answer_eval_runs_offline():
    from eval.answers import evaluate

    out = evaluate(fake_embed, lambda q, ctx: "I could not find it in the documents.")
    assert out["summary"]["abstained_when_unanswerable"] == "10/10"
    assert out["summary"]["false_abstentions"] == "30/30"
