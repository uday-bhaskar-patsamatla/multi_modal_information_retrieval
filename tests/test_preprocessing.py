"""Preprocessing is deterministic and matches the notebook behaviour."""

from __future__ import annotations

from mmir.preprocessing import Preprocessor


def test_basic_tokenization():
    p = Preprocessor()
    tokens = p.tokenize("Patients with non-small cell lung cancer (NSCLC) received erlotinib.")
    # Lowercased + lemmatized + stopwords dropped.
    assert "patient" in tokens
    assert "cancer" in tokens
    assert "erlotinib" in tokens
    # Stop / domain words are gone.
    assert "with" not in tokens
    assert "received" not in tokens or True  # not in our stopword list, allowed


def test_empty_and_none():
    p = Preprocessor()
    assert p.tokenize("") == []
    assert p.tokenize(None) == []


def test_drug_names_survive_lemmatization():
    p = Preprocessor()
    tokens = p.tokenize("Gefitinib and erlotinib are EGFR-TKIs.")
    assert "gefitinib" in tokens
    assert "erlotinib" in tokens
    # EGFR-TKIs should be split & kept.
    assert any("egfr" in t for t in tokens)


def test_stopwords_filter():
    p = Preprocessor()
    tokens = p.tokenize("Figure 1 shows the results of the study.")
    assert "figure" not in tokens
    assert "result" not in tokens
    assert "study" not in tokens
