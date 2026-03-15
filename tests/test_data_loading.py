"""
Tests for the data loading and preprocessing pipeline.

Covers:
- src/data/loaders.py      — parse_entities_column, TsvDatasetLoader
- src/data/preprocess.py   — validate_span, EntitySpan, Preprocessor, DatasetStats
- src/data/label_mapping.py — LabelMapping

All tests use in-memory fixtures (tmp_path for file I/O) and do not depend
on any real dataset files.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from src.data.label_mapping import LabelMapping
from src.data.loaders import RawRecord, TsvDatasetLoader, parse_entities_column
from src.data.preprocess import (
    DatasetStats,
    EntitySpan,
    Preprocessor,
    ProcessedDocument,
    SpanValidationError,
    validate_span,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LABEL_PASSPORT = "Паспортные данные РФ"
LABEL_INN = "ИНН"
LABEL_PHONE = "Телефон"


def _make_tsv(rows: list[tuple[str, str]], tmp_path: Path, name: str = "data.tsv") -> Path:
    """Write a minimal TSV file (no header, text\\tentities)."""
    p = tmp_path / name
    lines = [f"{text}\t{ents}" for text, ents in rows]
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def _make_record(
    row_idx: int,
    text: str,
    entities: list[tuple[int, int, str]],
    raw_entities: str = "",
) -> RawRecord:
    return RawRecord(
        row_idx=row_idx,
        text=text,
        raw_entities=raw_entities or str(entities),
        entities=entities,
    )


# ============================================================================
# parse_entities_column
# ============================================================================


class TestParseEntitiesColumn:
    def test_valid_list_of_tuples(self) -> None:
        raw = "[(71, 75, 'Паспортные данные РФ'), (82, 88, 'Паспортные данные РФ')]"
        result = parse_entities_column(raw)
        assert result == [(71, 75, LABEL_PASSPORT), (82, 88, LABEL_PASSPORT)]

    def test_double_quoted_labels(self) -> None:
        raw = '[(0, 5, "ИНН"), (10, 15, "Телефон")]'
        result = parse_entities_column(raw)
        assert result == [(0, 5, LABEL_INN), (10, 15, LABEL_PHONE)]

    def test_empty_list_literal(self) -> None:
        assert parse_entities_column("[]") == []

    def test_empty_string(self) -> None:
        assert parse_entities_column("") == []

    def test_whitespace_only(self) -> None:
        assert parse_entities_column("   ") == []

    def test_none_string(self) -> None:
        assert parse_entities_column("None") == []

    def test_nan_string(self) -> None:
        assert parse_entities_column("nan") == []

    def test_regex_fallback_malformed(self) -> None:
        # Missing outer brackets but tuples are present
        raw = "(71, 75, 'Паспортные данные РФ'), (82, 88, 'ИНН')"
        result = parse_entities_column(raw)
        assert result == [(71, 75, LABEL_PASSPORT), (82, 88, LABEL_INN)]

    def test_single_entity(self) -> None:
        raw = "[(0, 10, 'PHONE')]"
        result = parse_entities_column(raw)
        assert result == [(0, 10, "PHONE")]

    def test_invalid_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            parse_entities_column("not_a_list_at_all *** !!!")

    def test_official_example(self) -> None:
        """Exact example from the task description."""
        raw = "[(71, 75, 'Паспортные данные РФ'), (82, 88, 'Паспортные данные РФ')]"
        result = parse_entities_column(raw)
        assert result == [
            (71, 75, LABEL_PASSPORT),
            (82, 88, LABEL_PASSPORT),
        ]

    def test_list_with_spaces_in_label(self) -> None:
        raw = "[(5, 20, 'Полное имя человека')]"
        result = parse_entities_column(raw)
        assert result == [(5, 20, "Полное имя человека")]

    def test_preserves_order(self) -> None:
        raw = "[(10, 15, 'B'), (0, 5, 'A')]"
        result = parse_entities_column(raw)
        assert result[0] == (10, 15, "B")
        assert result[1] == (0, 5, "A")


# ============================================================================
# TsvDatasetLoader
# ============================================================================


class TestTsvDatasetLoader:
    def test_basic_load(self, tmp_path: Path) -> None:
        text = "Иванов Иван, тел. +79001234567"
        ents = "[(0, 12, 'Паспортные данные РФ')]"
        tsv = _make_tsv([(text, ents)], tmp_path)

        loader = TsvDatasetLoader(tsv)
        df = loader.load()

        assert len(df) == 1
        assert df.iloc[0]["text"] == text
        assert df.iloc[0]["entities"] == [(0, 12, LABEL_PASSPORT)]

    def test_multiple_rows(self, tmp_path: Path) -> None:
        rows = [
            ("Текст первый", "[(0, 5, 'ИНН')]"),
            ("Текст второй", "[]"),
            ("Текст третий", "[(3, 8, 'Телефон')]"),
        ]
        tsv = _make_tsv(rows, tmp_path)
        loader = TsvDatasetLoader(tsv)
        df = loader.load()

        assert len(df) == 3
        assert df.iloc[1]["entities"] == []

    def test_empty_entities_column(self, tmp_path: Path) -> None:
        tsv = _make_tsv([("Привет мир", "[]")], tmp_path)
        df = TsvDatasetLoader(tsv).load()
        assert df.iloc[0]["entities"] == []

    def test_on_error_skip(self, tmp_path: Path) -> None:
        rows = [
            ("Good row", "[(0, 4, 'X')]"),
            ("Bad row", "UNPARSEABLE!!!###"),
            ("Good row 2", "[(0, 3, 'Y')]"),
        ]
        tsv = _make_tsv(rows, tmp_path)
        df = TsvDatasetLoader(tsv, on_error="skip").load()
        assert len(df) == 2

    def test_on_error_empty(self, tmp_path: Path) -> None:
        rows = [("Bad row", "UNPARSEABLE!!!###")]
        tsv = _make_tsv(rows, tmp_path)
        df = TsvDatasetLoader(tsv, on_error="empty").load()
        assert len(df) == 1
        assert df.iloc[0]["entities"] == []
        assert df.iloc[0]["parse_error"] is not None

    def test_on_error_raise(self, tmp_path: Path) -> None:
        rows = [("Bad row", "UNPARSEABLE!!!###")]
        tsv = _make_tsv(rows, tmp_path)
        with pytest.raises(ValueError):
            TsvDatasetLoader(tsv, on_error="raise").load()

    def test_file_not_found_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            TsvDatasetLoader(tmp_path / "nonexistent.tsv").load()

    def test_as_records_returns_raw_record_objects(self, tmp_path: Path) -> None:
        tsv = _make_tsv([("Hello world", "[(0, 5, 'PHONE')]")], tmp_path)
        records = TsvDatasetLoader(tsv).as_records()
        assert len(records) == 1
        assert isinstance(records[0], RawRecord)
        assert records[0].entities == [(0, 5, "PHONE")]

    def test_row_idx_preserved(self, tmp_path: Path) -> None:
        rows = [("Row A", "[]"), ("Row B", "[(0, 3, 'X')]")]
        tsv = _make_tsv(rows, tmp_path)
        df = TsvDatasetLoader(tsv).load()
        assert df.iloc[0]["row_idx"] == 0
        assert df.iloc[1]["row_idx"] == 1

    def test_with_header_row(self, tmp_path: Path) -> None:
        p = tmp_path / "with_header.tsv"
        content = "text\tentities\nПривет мир\t[(0, 6, 'A')]\n"
        p.write_text(content, encoding="utf-8")
        df = TsvDatasetLoader(p, has_header=True).load()
        assert len(df) == 1
        assert df.iloc[0]["text"] == "Привет мир"

    def test_custom_column_indices(self, tmp_path: Path) -> None:
        p = tmp_path / "cols.tsv"
        p.write_text("extra\tМой текст\t[(0, 3, 'Z')]\n", encoding="utf-8")
        df = TsvDatasetLoader(p, text_col=1, entities_col=2).load()
        assert df.iloc[0]["text"] == "Мой текст"
        assert df.iloc[0]["entities"] == [(0, 3, "Z")]


# ============================================================================
# validate_span / EntitySpan
# ============================================================================


class TestValidateSpan:
    def test_valid_span(self) -> None:
        text = "Иван Петров"
        span = validate_span((0, 11, LABEL_PASSPORT), text)
        assert span == EntitySpan(start=0, end=11, label=LABEL_PASSPORT)

    def test_start_negative_raises(self) -> None:
        with pytest.raises(SpanValidationError, match="start"):
            validate_span((-1, 5, "X"), "hello")

    def test_end_equals_start_raises(self) -> None:
        with pytest.raises(SpanValidationError, match="end"):
            validate_span((3, 3, "X"), "hello world")

    def test_end_beyond_text_raises(self) -> None:
        with pytest.raises(SpanValidationError, match="len"):
            validate_span((0, 100, "X"), "short")

    def test_empty_label_raises(self) -> None:
        with pytest.raises(SpanValidationError, match="label"):
            validate_span((0, 5, ""), "hello world")

    def test_whitespace_label_raises(self) -> None:
        with pytest.raises(SpanValidationError, match="label"):
            validate_span((0, 5, "   "), "hello world")

    def test_end_equals_len_is_valid(self) -> None:
        text = "hello"
        span = validate_span((0, 5, "X"), text)
        assert span.end == 5

    def test_entity_span_length(self) -> None:
        span = EntitySpan(start=3, end=10, label="X")
        assert span.length() == 7

    def test_entity_span_to_tuple(self) -> None:
        span = EntitySpan(start=1, end=5, label="Y")
        assert span.to_tuple() == (1, 5, "Y")


# ============================================================================
# Preprocessor
# ============================================================================


class TestPreprocessor:
    def _make_records(self, items: list[tuple[str, list[tuple[int, int, str]]]]) -> list[RawRecord]:
        return [
            _make_record(i, text, entities)
            for i, (text, entities) in enumerate(items)
        ]

    def test_basic_preprocessing(self) -> None:
        text = "Иванов Иван позвонил"
        records = self._make_records([(text, [(0, 11, LABEL_PASSPORT)])])
        pp = Preprocessor()
        docs, stats = pp.run(records)
        assert len(docs) == 1
        assert docs[0].text == text
        assert docs[0].entities[0].label == LABEL_PASSPORT

    def test_empty_entities_row_counted(self) -> None:
        records = self._make_records([("Текст без ПДн", [])])
        pp = Preprocessor()
        _, stats = pp.run(records)
        assert stats.empty_rows == 1
        assert stats.total_rows == 1

    def test_invalid_span_dropped_when_flag_true(self) -> None:
        text = "short"
        records = self._make_records([(text, [(0, 999, "X")])])  # end out of bounds
        pp = Preprocessor(drop_invalid_spans=True)
        docs, stats = pp.run(records)
        assert len(docs) == 1  # doc kept, but span dropped
        assert docs[0].entities == []

    def test_invalid_span_drops_doc_when_flag_false(self) -> None:
        text = "short"
        records = self._make_records([(text, [(0, 999, "X")])])
        pp = Preprocessor(drop_invalid_spans=False)
        docs, stats = pp.run(records)
        assert len(docs) == 0
        assert stats.invalid_rows == 1

    def test_category_freq_counts(self) -> None:
        records = self._make_records([
            ("Иван Иванов тел 123", [(0, 11, LABEL_PASSPORT), (16, 19, LABEL_PHONE)]),
            ("ИНН 7701234567", [(4, 14, LABEL_INN)]),
        ])
        _, stats = Preprocessor().run(records)
        assert stats.category_freq[LABEL_PASSPORT] == 1
        assert stats.category_freq[LABEL_PHONE] == 1
        assert stats.category_freq[LABEL_INN] == 1

    def test_stats_total_entities(self) -> None:
        text = "A" * 20
        records = self._make_records([
            (text, [(0, 5, "A"), (6, 10, "B"), (11, 15, "C")]),
        ])
        _, stats = Preprocessor().run(records)
        assert stats.total_entities == 3

    def test_avg_text_length(self) -> None:
        records = self._make_records([
            ("Hello", []),
            ("Hello world", []),
        ])
        _, stats = Preprocessor().run(records)
        assert stats.avg_text_length == pytest.approx(8.0)  # (5 + 11) / 2

    def test_to_jsonl_and_from_jsonl_roundtrip(self, tmp_path: Path) -> None:
        text = "Иван Иванов"
        docs = [ProcessedDocument(
            doc_id="0",
            text=text,
            entities=[EntitySpan(start=0, end=4, label=LABEL_PASSPORT)],
        )]
        path = tmp_path / "out.jsonl"
        Preprocessor.to_jsonl(docs, path)
        loaded = Preprocessor.from_jsonl(path)
        assert len(loaded) == 1
        assert loaded[0].text == text
        assert loaded[0].entities[0].label == LABEL_PASSPORT

    def test_processed_document_spans_property(self) -> None:
        doc = ProcessedDocument(
            doc_id="1",
            text="test text",
            entities=[EntitySpan(start=0, end=4, label="X")],
        )
        assert doc.spans == [(0, 4, "X")]

    def test_processed_document_to_dict(self) -> None:
        doc = ProcessedDocument(
            doc_id="42",
            text="hello",
            entities=[EntitySpan(start=0, end=5, label="Y")],
        )
        d = doc.to_dict()
        assert d["doc_id"] == "42"
        assert d["text"] == "hello"
        assert d["entities"] == [{"start": 0, "end": 5, "label": "Y"}]

    def test_from_dict_roundtrip(self) -> None:
        original = ProcessedDocument(
            doc_id="7",
            text="Иванов",
            entities=[EntitySpan(start=0, end=6, label=LABEL_PASSPORT)],
        )
        restored = ProcessedDocument.from_dict(original.to_dict())
        assert restored.doc_id == original.doc_id
        assert restored.text == original.text
        assert restored.entities == original.entities

    def test_normalise_unicode_applied(self) -> None:
        # Non-breaking space should be converted to regular space
        text = "Иван\u00a0Иванов"
        records = self._make_records([(text, [])])
        pp = Preprocessor(normalize=True)
        docs, _ = pp.run(records)
        assert "\u00a0" not in docs[0].text

    def test_normalise_unicode_skipped_when_disabled(self) -> None:
        text = "Иван\u00a0Иванов"
        records = self._make_records([(text, [])])
        pp = Preprocessor(normalize=False)
        docs, _ = pp.run(records)
        assert "\u00a0" in docs[0].text


# ============================================================================
# DatasetStats
# ============================================================================


class TestDatasetStats:
    def test_non_empty_rows(self) -> None:
        stats = DatasetStats(total_rows=10, empty_rows=3)
        assert stats.non_empty_rows == 7

    def test_avg_text_length_empty(self) -> None:
        stats = DatasetStats()
        assert stats.avg_text_length == 0.0

    def test_avg_entities_per_doc_empty(self) -> None:
        stats = DatasetStats()
        assert stats.avg_entities_per_doc == 0.0

    def test_to_dict_keys(self) -> None:
        stats = DatasetStats(total_rows=5, empty_rows=1, total_entities=10)
        d = stats.to_dict()
        for key in ("total_rows", "empty_rows", "total_entities",
                    "avg_text_length", "category_freq"):
            assert key in d


# ============================================================================
# LabelMapping
# ============================================================================


class TestLabelMapping:
    def test_from_labels_bio(self) -> None:
        lm = LabelMapping.from_labels(["PHONE", "EMAIL"])
        assert "O" in lm
        assert "B-PHONE" in lm
        assert "I-PHONE" in lm
        assert "B-EMAIL" in lm
        assert lm.label2id("O") == 0

    def test_from_labels_no_bio(self) -> None:
        lm = LabelMapping.from_labels(["PHONE", "EMAIL"], include_bio=False)
        assert "PHONE" in lm
        assert "EMAIL" in lm
        assert "B-PHONE" not in lm

    def test_from_spans(self) -> None:
        span_lists = [
            [(0, 5, LABEL_PASSPORT), (6, 10, LABEL_INN)],
            [(0, 3, LABEL_PHONE)],
        ]
        lm = LabelMapping.from_spans(span_lists)
        for label in (LABEL_PASSPORT, LABEL_INN, LABEL_PHONE):
            assert f"B-{label}" in lm
            assert f"I-{label}" in lm

    def test_num_labels(self) -> None:
        lm = LabelMapping.from_labels(["A", "B", "C"])
        # O + 2*(A, B, C) = 1 + 6 = 7
        assert lm.num_labels == 7

    def test_id2label_roundtrip(self) -> None:
        lm = LabelMapping.from_labels(["X"])
        for label in lm.all_labels:
            idx = lm.label2id(label)
            assert lm.id2label(idx) == label

    def test_unknown_label_raises(self) -> None:
        lm = LabelMapping.from_labels(["PHONE"])
        with pytest.raises(KeyError):
            lm.label2id("NONEXISTENT")

    def test_get_label2id_default(self) -> None:
        lm = LabelMapping.from_labels(["PHONE"])
        assert lm.get_label2id("MISSING", default=-99) == -99

    def test_category_labels(self) -> None:
        lm = LabelMapping.from_labels(["PHONE", "EMAIL"])
        cats = lm.category_labels
        assert "PHONE" in cats
        assert "EMAIL" in cats
        assert "O" not in cats

    def test_deduplicate_labels(self) -> None:
        lm = LabelMapping.from_labels(["A", "A", "B", "A"])
        cats = lm.category_labels
        assert cats.count("A") == 1

    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        lm = LabelMapping.from_labels([LABEL_PASSPORT, LABEL_INN])
        path = tmp_path / "label_map.json"
        lm.save(path)

        lm2 = LabelMapping.load(path)
        assert lm2.num_labels == lm.num_labels
        for label in lm.all_labels:
            assert lm2.label2id(label) == lm.label2id(label)

    def test_save_json_is_readable(self, tmp_path: Path) -> None:
        lm = LabelMapping.from_labels(["X"])
        path = tmp_path / "lm.json"
        lm.save(path)
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        assert "label2id" in data
        assert "bio_expanded" in data

    def test_contains_operator(self) -> None:
        lm = LabelMapping.from_labels(["PHONE"])
        assert "B-PHONE" in lm
        assert "B-EMAIL" not in lm

    def test_len(self) -> None:
        lm = LabelMapping.from_labels(["A"])
        assert len(lm) == 3  # O, B-A, I-A

    def test_repr_contains_num_labels(self) -> None:
        lm = LabelMapping.from_labels(["A", "B"])
        assert "num_labels" in repr(lm)

    def test_bio_expanded_flag(self) -> None:
        lm_bio = LabelMapping.from_labels(["X"], include_bio=True)
        lm_plain = LabelMapping.from_labels(["X"], include_bio=False)
        assert lm_bio.bio_expanded is True
        assert lm_plain.bio_expanded is False
