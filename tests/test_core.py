import pytest

from src.chunker import chunk_text
from src.document_loader import load_pages
from src.evaluation import precision_at_k, recall_at_k, reciprocal_rank
from src.fusion import reciprocal_rank_fusion


def test_chunks_overlap():
    assert chunk_text("a b c d e", 3, 1) == ["a b c", "c d e"]
    assert chunk_text("", 3, 1) == []


def test_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a", 3, 3)


def test_loader():
    assert load_pages("a.md", b"hello") == [(1, "hello")]
    with pytest.raises(ValueError):
        load_pages("a.exe", b"")


def test_fusion():
    assert reciprocal_rank_fusion([["a", "b"], ["b", "c"]])[0] == "b"


def test_metrics():
    assert precision_at_k(["a", "b"], {"b"}, 2) == 0.5
    assert recall_at_k(["a", "b"], {"b", "z"}, 2) == 0.5
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
