"""
Unit tests for the token-classification training preparation pipeline.

Coverage
────────
build_bio_label_vocab
    - Deterministic ordering
    - O always at index 0
    - B-/I- pairs for each category
    - Duplicate categories collapsed

align_labels_to_tokens
    - Empty span list → all O or ignore_index for special tokens
    - Single-token entity → B- label
    - Multi-token entity (B- + I-)
    - Multiple non-adjacent entities
    - Adjacent entities (no gap)
    - Special tokens get ignore_index
    - Token fully inside span
    - Token straddling span boundary (partial overlap)
    - Unknown label in label2id → ignore_index
    - label_all_tokens=True vs False (subword handling)
    - Trailing entity (no closing O token)
    - Entity spanning entire text

NerTokenDataset
    - Length matches docs list
    - __getitem__ returns correct keys and tensor dtypes
    - Labels length matches input_ids length
    - Cached retrieval (same object on second call)
    - Empty entities doc → all O labels

split_docs
    - Correct split sizes
    - Reproducibility (same seed → same split)
    - Different seeds → different splits
    - val_size at boundary (0, 1 doc)

kfold_split
    - Correct fold sizes
    - All docs covered (union of val folds = all docs)
    - fold out of range raises ValueError

set_seed
    - Torch determinism after setting seed

load_documents (integration with actual train file)
    - Successfully loads data/raw/train_dataset.tsv
    - Returns list[ProcessedDocument]
    - Labels match expected set from the real dataset
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from src.data.preprocess import EntitySpan, ProcessedDocument
from src.models.train_tokencls import (
    NerTokenDataset,
    TrainConfig,
    align_labels_to_tokens,
    build_bio_label_vocab,
    id2label_from_vocab,
    kfold_split,
    load_documents,
    set_seed,
    split_docs,
)

# ---------------------------------------------------------------------------
# Constants and helpers
# ---------------------------------------------------------------------------

TRAIN_FILE = Path("data/raw/train_dataset.tsv")

# Minimal BIO vocab for most tests
LABELS = ["ФИО", "Номер телефона", "Email"]
VOCAB = build_bio_label_vocab(LABELS)

# Canonical offset: special token → (0, 0), real token → (a, b) with a < b
OFFSETS_CLS_HELLO_WORLD_SEP = [
    (0, 0),    # [CLS]
    (0, 5),    # "hello"
    (6, 11),   # "world"
    (0, 0),    # [SEP]
]


def _doc(text: str, entities: list[tuple[int, int, str]]) -> ProcessedDocument:
    """Build a ProcessedDocument from raw data for testing."""
    return ProcessedDocument(
        doc_id="test",
        text=text,
        entities=[EntitySpan(start=s, end=e, label=l) for s, e, l in entities],
    )


def _mock_tokenizer(offset_mapping: list[tuple[int, int]]) -> Any:
    """Build a mock HF tokenizer that returns the given offset_mapping."""
    enc = MagicMock()
    enc.__getitem__ = lambda self, key: {
        "input_ids": [0] * len(offset_mapping),
        "attention_mask": [1] * len(offset_mapping),
        "offset_mapping": offset_mapping,
    }[key]
    enc.__contains__ = lambda self, key: key in {"input_ids", "attention_mask", "offset_mapping"}
    tok = MagicMock()
    tok.return_value = enc
    return tok


# ===========================================================================
# build_bio_label_vocab
# ===========================================================================


class TestBuildBioLabelVocab:
    def test_o_is_zero(self) -> None:
        vocab = build_bio_label_vocab(["X"])
        assert vocab["O"] == 0

    def test_b_before_i(self) -> None:
        vocab = build_bio_label_vocab(["X"])
        assert vocab["B-X"] < vocab["I-X"]

    def test_deterministic_order(self) -> None:
        vocab1 = build_bio_label_vocab(["Б", "А"])
        vocab2 = build_bio_label_vocab(["А", "Б"])
        # Same result regardless of input order (sorts alphabetically)
        assert vocab1 == vocab2

    def test_alphabetical_category_order(self) -> None:
        vocab = build_bio_label_vocab(["Б", "А"])
        # "А" < "Б" alphabetically → B-А at 1, I-А at 2, B-Б at 3, I-Б at 4
        assert vocab["B-А"] < vocab["B-Б"]

    def test_duplicate_categories_collapsed(self) -> None:
        vocab = build_bio_label_vocab(["X", "X", "X"])
        # Only one B-X and one I-X
        assert sum(1 for k in vocab if "X" in k) == 2

    def test_total_size(self) -> None:
        cats = ["A", "B", "C"]
        vocab = build_bio_label_vocab(cats)
        # O + 2 * len(cats)
        assert len(vocab) == 1 + 2 * len(cats)

    def test_all_expected_keys(self) -> None:
        vocab = build_bio_label_vocab(["ФИО"])
        assert "O" in vocab
        assert "B-ФИО" in vocab
        assert "I-ФИО" in vocab

    def test_id2label_roundtrip(self) -> None:
        vocab = build_bio_label_vocab(LABELS)
        inv = id2label_from_vocab(vocab)
        for label, idx in vocab.items():
            assert inv[idx] == label


# ===========================================================================
# align_labels_to_tokens
# ===========================================================================


class TestAlignLabelsEmpty:
    """No entity spans → tokens get O or ignore_index."""

    def test_all_o_no_spans(self) -> None:
        offsets = [(0, 3), (4, 7)]
        labels = align_labels_to_tokens([], offsets, VOCAB)
        assert labels == [VOCAB["O"], VOCAB["O"]]

    def test_special_tokens_ignored_no_spans(self) -> None:
        offsets = OFFSETS_CLS_HELLO_WORLD_SEP
        labels = align_labels_to_tokens([], offsets, VOCAB)
        assert labels[0] == -100   # [CLS]
        assert labels[3] == -100   # [SEP]
        assert labels[1] == VOCAB["O"]
        assert labels[2] == VOCAB["O"]

    def test_empty_offset_mapping(self) -> None:
        labels = align_labels_to_tokens([], [], VOCAB)
        assert labels == []


class TestAlignLabelsSingleEntity:
    """Single-token entity → exactly one B-."""

    def test_single_token_b_label(self) -> None:
        # text: "Иван" in span (0,4) → token offset (0,4)
        offsets = [(0, 4)]
        spans = [(0, 4, "ФИО")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        assert labels == [VOCAB["B-ФИО"]]

    def test_entity_surrounded_by_o(self) -> None:
        # [O] [B-ФИО] [O]
        offsets = [(0, 3), (4, 8), (9, 12)]
        spans = [(4, 8, "ФИО")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        assert labels[0] == VOCAB["O"]
        assert labels[1] == VOCAB["B-ФИО"]
        assert labels[2] == VOCAB["O"]


class TestAlignLabelsMultiToken:
    """Multi-token entity → B- then I-."""

    def test_two_token_entity(self) -> None:
        # "Иван Иванов": tokens (0,4) and (5,11) — gap at space → word boundary
        offsets = [(0, 4), (5, 11)]
        spans = [(0, 11, "ФИО")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        assert labels[0] == VOCAB["B-ФИО"]
        assert labels[1] == VOCAB["I-ФИО"]

    def test_three_token_entity(self) -> None:
        # Gaps between tokens (spaces at 3 and 7) → three separate words
        offsets = [(0, 3), (4, 7), (8, 11)]
        spans = [(0, 11, "ФИО")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        assert labels[0] == VOCAB["B-ФИО"]
        assert labels[1] == VOCAB["I-ФИО"]
        assert labels[2] == VOCAB["I-ФИО"]

    def test_entity_with_cls_sep(self) -> None:
        # [CLS] B-ФИО I-ФИО [SEP]  — gap between (0,4) and (5,11) → word boundary
        offsets = [(0, 0), (0, 4), (5, 11), (0, 0)]
        spans = [(0, 11, "ФИО")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        assert labels[0] == -100
        assert labels[1] == VOCAB["B-ФИО"]
        assert labels[2] == VOCAB["I-ФИО"]
        assert labels[3] == -100


class TestAlignLabelsMultipleEntities:
    """Multiple non-adjacent entities."""

    def test_two_separate_entities(self) -> None:
        # O B-ФИО O B-Email O
        offsets = [(0, 2), (3, 7), (8, 9), (10, 18), (18, 19)]
        spans = [(3, 7, "ФИО"), (10, 18, "Email")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        assert labels[0] == VOCAB["O"]
        assert labels[1] == VOCAB["B-ФИО"]
        assert labels[2] == VOCAB["O"]
        assert labels[3] == VOCAB["B-Email"]
        assert labels[4] == VOCAB["O"]

    def test_two_adjacent_entities(self) -> None:
        # B-ФИО B-Email (no gap between entities)
        offsets = [(0, 5), (5, 10)]
        spans = [(0, 5, "ФИО"), (5, 10, "Email")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        assert labels[0] == VOCAB["B-ФИО"]
        assert labels[1] == VOCAB["B-Email"]  # new entity → B- not I-


class TestAlignLabelsBoundaryOverlap:
    """Token partially overlapping span boundary."""

    def test_token_starts_before_span(self) -> None:
        # Token (0,6) overlaps span (3,9): tok_start(0) < span_end(9) AND tok_end(6) > span_start(3)
        # Second token (7,13) — gap from 6 → word-initial within span
        offsets = [(0, 6), (7, 13)]
        spans = [(3, 10, "ФИО")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        # First overlapping token → B-
        assert labels[0] == VOCAB["B-ФИО"]
        assert labels[1] == VOCAB["I-ФИО"]

    def test_token_ends_after_span(self) -> None:
        # Tokens with gaps: (0,3) no overlap, (4,7) → B-, (8,14) → I-
        offsets = [(0, 3), (4, 7), (8, 14)]
        spans = [(4, 11, "ФИО")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        assert labels[0] == VOCAB["O"]
        assert labels[1] == VOCAB["B-ФИО"]
        assert labels[2] == VOCAB["I-ФИО"]


class TestAlignLabelsSubword:
    """Subword token handling (label_all_tokens flag)."""

    def test_subword_gets_ignore_by_default(self) -> None:
        # "Иванов" split into subwords: (5,9) no gap to (9,11) → subword
        offsets = [(0, 4), (5, 9), (9, 11), (12, 15)]
        # Span covers (5, 11): "Ивано" + "в"
        spans = [(5, 11, "ФИО")]
        labels = align_labels_to_tokens(
            spans, offsets, VOCAB, label_all_tokens=False
        )
        assert labels[0] == VOCAB["O"]
        assert labels[1] == VOCAB["B-ФИО"]   # word-initial → B-
        assert labels[2] == -100              # subword continuation → ignore
        assert labels[3] == VOCAB["O"]

    def test_subword_gets_i_label_when_flag_set(self) -> None:
        offsets = [(0, 4), (5, 9), (9, 11), (12, 15)]
        spans = [(5, 11, "ФИО")]
        labels = align_labels_to_tokens(
            spans, offsets, VOCAB, label_all_tokens=True
        )
        assert labels[1] == VOCAB["B-ФИО"]
        assert labels[2] == VOCAB["I-ФИО"]   # NOT ignore_index

    def test_word_initial_subword_gets_i_label(self) -> None:
        # Two separate words in span, second word has subwords
        # "Иван"(0,4) " "(4,5) "Ивано"(5,9) "##в"(9,11)
        # Gap between (4) and (5) → (5,9) is word-initial → I- (continuation of span)
        # (9,11) has no gap from (9) → subword
        offsets = [(0, 4), (5, 9), (9, 11)]
        spans = [(0, 11, "ФИО")]
        labels = align_labels_to_tokens(
            spans, offsets, VOCAB, label_all_tokens=False
        )
        assert labels[0] == VOCAB["B-ФИО"]   # first token of span
        assert labels[1] == VOCAB["I-ФИО"]   # new word inside span (word-initial)
        assert labels[2] == -100              # subword of second word → ignore


class TestAlignLabelsSpecialCases:
    def test_unknown_label_returns_ignore(self) -> None:
        offsets = [(0, 5)]
        spans = [(0, 5, "НеизвестнаяКатегория")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        # B-НеизвестнаяКатегория not in VOCAB → ignore_index
        assert labels[0] == -100

    def test_trailing_entity_without_closing_o(self) -> None:
        # Gap at 5→6 → two words, both inside span
        offsets = [(0, 5), (6, 11)]
        spans = [(0, 11, "ФИО")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        assert labels[0] == VOCAB["B-ФИО"]
        assert labels[1] == VOCAB["I-ФИО"]

    def test_span_covers_entire_text(self) -> None:
        # Gaps: 3→4, 7→8 → three words
        offsets = [(0, 3), (4, 7), (8, 11)]
        spans = [(0, 11, "Email")]
        labels = align_labels_to_tokens(spans, offsets, VOCAB)
        assert labels[0] == VOCAB["B-Email"]
        assert labels[1] == VOCAB["I-Email"]
        assert labels[2] == VOCAB["I-Email"]

    def test_custom_ignore_index(self) -> None:
        offsets = [(0, 0), (0, 5)]  # special + real
        labels = align_labels_to_tokens([], offsets, VOCAB, ignore_index=-999)
        assert labels[0] == -999

    def test_span_list_ordering_matters_not(self) -> None:
        """Spans given in reverse order → same result (internal sort)."""
        offsets = [(0, 4), (5, 9)]
        spans_fwd = [(0, 4, "ФИО"), (5, 9, "Email")]
        spans_rev = [(5, 9, "Email"), (0, 4, "ФИО")]
        labels_fwd = align_labels_to_tokens(spans_fwd, offsets, VOCAB)
        labels_rev = align_labels_to_tokens(spans_rev, offsets, VOCAB)
        assert labels_fwd == labels_rev


# ===========================================================================
# NerTokenDataset
# ===========================================================================


class TestNerTokenDataset:
    TEXT = "Иван Иванов позвонил"
    SPANS = [(0, 11, "ФИО")]
    # Simulate: [CLS](0,0) "Иван"(0,4) "Иванов"(5,11) "позвонил"(12,20) [SEP](0,0)
    OFFSETS = [(0, 0), (0, 4), (5, 11), (12, 20), (0, 0)]

    def _make_dataset(self) -> NerTokenDataset:
        doc = _doc(self.TEXT, self.SPANS)
        tokenizer = _mock_tokenizer(self.OFFSETS)
        return NerTokenDataset(
            docs=[doc],
            tokenizer=tokenizer,
            label2id=VOCAB,
            max_length=128,
        )

    def test_length(self) -> None:
        ds = self._make_dataset()
        assert len(ds) == 1

    def test_getitem_returns_dict(self) -> None:
        ds = self._make_dataset()
        item = ds[0]
        assert isinstance(item, dict)

    def test_required_keys_present(self) -> None:
        ds = self._make_dataset()
        item = ds[0]
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" in item

    def test_tensor_dtypes(self) -> None:
        ds = self._make_dataset()
        item = ds[0]
        assert item["input_ids"].dtype == torch.long
        assert item["attention_mask"].dtype == torch.long
        assert item["labels"].dtype == torch.long

    def test_labels_length_matches_input_ids(self) -> None:
        ds = self._make_dataset()
        item = ds[0]
        assert item["input_ids"].shape[0] == item["labels"].shape[0]

    def test_labels_correct_values(self) -> None:
        ds = self._make_dataset()
        item = ds[0]
        labels = item["labels"].tolist()
        # [CLS]=ignore, "Иван"=B-ФИО, "Иванов"=I-ФИО, "позвонил"=O, [SEP]=ignore
        assert labels[0] == -100
        assert labels[1] == VOCAB["B-ФИО"]
        assert labels[2] == VOCAB["I-ФИО"]
        assert labels[3] == VOCAB["O"]
        assert labels[4] == -100

    def test_cache_returns_same_object(self) -> None:
        ds = self._make_dataset()
        item1 = ds[0]
        item2 = ds[0]
        assert item1 is item2

    def test_empty_entities_all_o(self) -> None:
        doc = _doc(self.TEXT, [])
        tokenizer = _mock_tokenizer(self.OFFSETS)
        ds = NerTokenDataset([doc], tokenizer, VOCAB)
        labels = ds[0]["labels"].tolist()
        for i, lbl in enumerate(labels):
            if self.OFFSETS[i][0] == self.OFFSETS[i][1]:
                assert lbl == -100
            else:
                assert lbl == VOCAB["O"]

    def test_multiple_docs(self) -> None:
        docs = [_doc(self.TEXT, self.SPANS)] * 5
        tokenizer = _mock_tokenizer(self.OFFSETS)
        ds = NerTokenDataset(docs, tokenizer, VOCAB)
        assert len(ds) == 5


# ===========================================================================
# split_docs
# ===========================================================================


class TestSplitDocs:
    DOCS = [_doc(f"text {i}", []) for i in range(100)]

    def test_correct_sizes(self) -> None:
        train, val = split_docs(self.DOCS, val_size=0.1, seed=42)
        assert len(val) == 10
        assert len(train) == 90
        assert len(train) + len(val) == 100

    def test_no_overlap(self) -> None:
        train, val = split_docs(self.DOCS, val_size=0.1, seed=42)
        train_ids = {id(d) for d in train}
        val_ids = {id(d) for d in val}
        assert train_ids.isdisjoint(val_ids)

    def test_reproducible(self) -> None:
        t1, v1 = split_docs(self.DOCS, val_size=0.2, seed=7)
        t2, v2 = split_docs(self.DOCS, val_size=0.2, seed=7)
        assert [d.text for d in t1] == [d.text for d in t2]

    def test_different_seeds_differ(self) -> None:
        t1, _ = split_docs(self.DOCS, val_size=0.2, seed=1)
        t2, _ = split_docs(self.DOCS, val_size=0.2, seed=2)
        assert [d.text for d in t1] != [d.text for d in t2]

    def test_small_val_at_least_one(self) -> None:
        tiny = [_doc("x", [])] * 5
        _, val = split_docs(tiny, val_size=0.01, seed=42)
        assert len(val) >= 1


# ===========================================================================
# kfold_split
# ===========================================================================


class TestKfoldSplit:
    DOCS = [_doc(f"doc{i}", []) for i in range(50)]

    def test_correct_val_size(self) -> None:
        _, val = kfold_split(self.DOCS, n_folds=5, fold=0, seed=42)
        # 50 docs / 5 folds = 10 per fold
        assert len(val) == 10

    def test_train_plus_val_is_total(self) -> None:
        train, val = kfold_split(self.DOCS, n_folds=5, fold=2, seed=42)
        assert len(train) + len(val) == 50

    def test_no_overlap(self) -> None:
        train, val = kfold_split(self.DOCS, n_folds=5, fold=0, seed=42)
        train_ids = {d.text for d in train}
        val_ids = {d.text for d in val}
        assert train_ids.isdisjoint(val_ids)

    def test_all_folds_cover_all_docs(self) -> None:
        """Union of all val folds should equal all documents."""
        all_val: set[str] = set()
        for f in range(5):
            _, val = kfold_split(self.DOCS, n_folds=5, fold=f, seed=42)
            all_val.update(d.text for d in val)
        all_doc_texts = {d.text for d in self.DOCS}
        assert all_val == all_doc_texts

    def test_invalid_fold_raises(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            kfold_split(self.DOCS, n_folds=5, fold=5, seed=42)

    def test_last_fold_gets_remainder(self) -> None:
        # 53 docs, 5 folds: last fold gets the remainder
        docs = [_doc(f"d{i}", []) for i in range(53)]
        _, val = kfold_split(docs, n_folds=5, fold=4, seed=42)
        # Last fold: 53 // 5 * 4 = 40; val = docs[40:53] = 13
        assert len(val) == 53 - 4 * (53 // 5)


# ===========================================================================
# TrainConfig
# ===========================================================================


class TestTrainConfig:
    def test_defaults(self) -> None:
        cfg = TrainConfig()
        assert cfg.batch_size == 16
        assert cfg.epochs == 5
        assert cfg.seed == 42

    def test_eval_batch_size_auto(self) -> None:
        cfg = TrainConfig(batch_size=8, eval_batch_size=0)
        # __post_init__ sets eval_batch_size = 2 * batch_size
        assert cfg.eval_batch_size == 16

    def test_eval_batch_size_explicit(self) -> None:
        cfg = TrainConfig(batch_size=8, eval_batch_size=4)
        assert cfg.eval_batch_size == 4


# ===========================================================================
# set_seed
# ===========================================================================


class TestSetSeed:
    def test_same_seed_same_random(self) -> None:
        set_seed(42)
        t1 = torch.rand(10)
        set_seed(42)
        t2 = torch.rand(10)
        assert torch.allclose(t1, t2)

    def test_different_seed_different_random(self) -> None:
        set_seed(1)
        t1 = torch.rand(10)
        set_seed(2)
        t2 = torch.rand(10)
        assert not torch.allclose(t1, t2)


# ===========================================================================
# Integration: load_documents with real train file
# ===========================================================================


@pytest.mark.skipif(
    not TRAIN_FILE.exists(),
    reason=f"Train file not found at {TRAIN_FILE}",
)
class TestLoadDocuments:
    def test_loads_successfully(self) -> None:
        docs = load_documents(TRAIN_FILE)
        assert isinstance(docs, list)
        assert len(docs) > 0

    def test_returns_processed_documents(self) -> None:
        docs = load_documents(TRAIN_FILE)
        assert all(isinstance(d, ProcessedDocument) for d in docs)

    def test_total_row_count_in_range(self) -> None:
        docs = load_documents(TRAIN_FILE)
        # Dataset has 8287 rows, some may be skipped → expect at least 5000
        assert len(docs) >= 5000

    def test_labels_are_strings(self) -> None:
        docs = load_documents(TRAIN_FILE)
        for doc in docs:
            for span in doc.entities:
                assert isinstance(span.label, str)
                assert len(span.label) > 0

    def test_known_labels_present(self) -> None:
        docs = load_documents(TRAIN_FILE)
        all_labels = {e.label for doc in docs for e in doc.entities}
        # These labels are confirmed to be in the dataset
        assert "ФИО" in all_labels
        assert "Номер телефона" in all_labels
        assert "Email" in all_labels

    def test_all_30_categories_present(self) -> None:
        docs = load_documents(TRAIN_FILE)
        all_labels = {e.label for doc in docs for e in doc.entities}
        assert len(all_labels) == 30

    def test_build_vocab_from_real_data(self) -> None:
        docs = load_documents(TRAIN_FILE)
        cats = sorted({e.label for doc in docs for e in doc.entities})
        vocab = build_bio_label_vocab(cats)
        assert vocab["O"] == 0
        assert len(vocab) == 1 + 2 * len(cats)

    def test_spans_within_text_bounds(self) -> None:
        docs = load_documents(TRAIN_FILE)
        for doc in docs:
            for span in doc.entities:
                assert span.start >= 0
                assert span.end <= len(doc.text)
                assert span.start < span.end
