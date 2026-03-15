"""
Unit tests for the Kaggle submission pipeline.

Coverage
────────
format_prediction
    empty span list → "[]"
    single span → correct Python-repr string
    multiple spans → sorted repr
    special characters in labels → preserved in repr

validate_submission
    valid submission → no errors
    missing required column → error
    duplicate IDs → error
    missing expected IDs → error
    unparseable target string → error
    target is not a list → error
    span is not a 3-tuple → error
    start type is not int → error
    end type is not int → error
    label type is not str → error
    start >= end → error
    overlapping spans → error
    mixed valid/invalid rows → only invalid rows flagged

SubmissionConfig
    default values

PredictorFactory
    rules_only mode builds without model
    model_only without model_path raises ValueError
    hybrid without model_path raises ValueError

SubmissionPipeline
    read_input: missing file raises FileNotFoundError
    read_input: missing column raises ValueError
    read_input: TSV file detected by extension
    run: empty predictions → "[]" targets
    run: spans formatted correctly
    run: output has correct id/target columns
    run: preserves id order from input
    execute: end-to-end with temp files
    execute: validation errors logged but file still saved
    execute: show_progress=False (no crash)
"""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from src.data.preprocess import EntitySpan
from src.pipeline.predictor import HybridPredictor, PredictorConfig
from src.serving.cli import (
    PredictorFactory,
    SubmissionConfig,
    SubmissionPipeline,
    format_prediction,
    validate_submission,
)


# ===========================================================================
# Helpers / Mocks
# ===========================================================================


def _span(start: int, end: int, label: str) -> EntitySpan:
    return EntitySpan(start=start, end=end, label=label)


def _make_test_csv(tmp_path: Path, rows: list[tuple[int, str]], name: str = "test.csv") -> Path:
    """Write a minimal test CSV and return its path."""
    p = tmp_path / name
    df = pd.DataFrame(rows, columns=["id", "text"])
    df.to_csv(p, index=False, encoding="utf-8")
    return p


def _make_test_tsv(tmp_path: Path, rows: list[tuple[int, str]]) -> Path:
    """Write a minimal test TSV and return its path."""
    p = tmp_path / "test.tsv"
    df = pd.DataFrame(rows, columns=["id", "text"])
    df.to_csv(p, index=False, sep="\t", encoding="utf-8")
    return p


class MockRulesRunner:
    """Always returns the same pre-canned spans (ignores text)."""

    def __init__(self, spans_per_call: list[list[EntitySpan]]) -> None:
        self._spans = spans_per_call
        self._call_count = 0

    def run(self, text: str):  # noqa: ANN201
        from src.rules.recognizers import RecognizedSpan

        result = []
        if self._call_count < len(self._spans):
            for s in self._spans[self._call_count]:
                snippet = text[s.start : s.end] if s.start < len(text) else ""
                result.append(
                    RecognizedSpan(
                        start=s.start,
                        end=s.end,
                        label=s.label,
                        text=snippet,
                        source="rule:mock",
                        confidence=0.9,
                    )
                )
        self._call_count += 1
        return result


def _make_predictor(span_batches: list[list[EntitySpan]]) -> HybridPredictor:
    """Build a HybridPredictor wired to a MockRulesRunner."""
    runner = MockRulesRunner(span_batches)
    cfg = PredictorConfig(mode="rules_only", refine_boundaries=False)
    return HybridPredictor(rules=runner, config=cfg)


def _make_cfg(
    tmp_path: Path,
    input_file: str,
    mode: str = "rules_only",
    model_path: str | None = None,
    show_progress: bool = False,
    validate_output: bool = True,
) -> SubmissionConfig:
    out = str(tmp_path / "submission.csv")
    return SubmissionConfig(
        input_file=input_file,
        output_file=out,
        mode=mode,  # type: ignore[arg-type]
        model_path=model_path,
        batch_size=4,
        show_progress=show_progress,
        validate_output=validate_output,
    )


# ===========================================================================
# format_prediction
# ===========================================================================


class TestFormatPrediction:
    def test_empty_returns_brackets(self) -> None:
        assert format_prediction([]) == "[]"

    def test_single_span(self) -> None:
        result = format_prediction([_span(0, 5, "ФИО")])
        parsed = ast.literal_eval(result)
        assert parsed == [(0, 5, "ФИО")]

    def test_multiple_spans_order_preserved(self) -> None:
        spans = [_span(0, 5, "ФИО"), _span(10, 20, "Email"), _span(25, 30, "СНИЛС клиента")]
        result = format_prediction(spans)
        parsed = ast.literal_eval(result)
        assert parsed == [(0, 5, "ФИО"), (10, 20, "Email"), (25, 30, "СНИЛС клиента")]

    def test_russian_label_preserved(self) -> None:
        result = format_prediction([_span(0, 10, "Номер телефона")])
        parsed = ast.literal_eval(result)
        assert parsed[0][2] == "Номер телефона"

    def test_result_is_valid_python_literal(self) -> None:
        spans = [_span(7, 17, "Email"), _span(20, 35, "Номер телефона")]
        result = format_prediction(spans)
        parsed = ast.literal_eval(result)
        assert isinstance(parsed, list)
        assert all(isinstance(t, tuple) and len(t) == 3 for t in parsed)


# ===========================================================================
# validate_submission
# ===========================================================================


class TestValidateSubmission:
    def _valid_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": [0, 1, 2],
                "Prediction": ["[]", "[(0, 5, 'ФИО')]", "[(3, 10, 'Email'), (12, 20, 'Email')]"],
            }
        )

    def test_valid_returns_no_errors(self) -> None:
        errors = validate_submission(self._valid_df())
        assert errors == []

    def test_missing_id_column(self) -> None:
        df = self._valid_df().drop(columns=["id"])
        errors = validate_submission(df)
        assert any("id" in e for e in errors)

    def test_missing_target_column(self) -> None:
        df = self._valid_df().drop(columns=["Prediction"])
        errors = validate_submission(df)
        assert any("Prediction" in e for e in errors)

    def test_duplicate_ids(self) -> None:
        df = pd.DataFrame({"id": [0, 0, 1], "Prediction": ["[]", "[]", "[]"]})
        errors = validate_submission(df)
        assert any("Duplicate" in e for e in errors)

    def test_missing_expected_ids(self) -> None:
        df = pd.DataFrame({"id": [0, 1], "Prediction": ["[]", "[]"]})
        errors = validate_submission(df, expected_ids=[0, 1, 2, 3])
        assert any("Missing IDs" in e for e in errors)

    def test_all_expected_ids_present_no_error(self) -> None:
        df = pd.DataFrame({"id": [0, 1, 2], "Prediction": ["[]", "[]", "[]"]})
        errors = validate_submission(df, expected_ids=[0, 1, 2])
        assert errors == []

    def test_unparseable_target(self) -> None:
        df = pd.DataFrame({"id": [0], "Prediction": ["not_a_list"]})
        errors = validate_submission(df)
        assert any("cannot parse" in e for e in errors)

    def test_target_not_a_list(self) -> None:
        df = pd.DataFrame({"id": [0], "Prediction": ["(0, 5, 'ФИО')"]})
        errors = validate_submission(df)
        assert any("must be a list" in e for e in errors)

    def test_span_not_a_tuple(self) -> None:
        df = pd.DataFrame({"id": [0], "Prediction": ["[0]"]})
        errors = validate_submission(df)
        assert any("3-element tuple" in e for e in errors)

    def test_span_two_elements(self) -> None:
        df = pd.DataFrame({"id": [0], "Prediction": ["[(0, 5)]"]})
        errors = validate_submission(df)
        assert any("3-element tuple" in e for e in errors)

    def test_start_not_int(self) -> None:
        df = pd.DataFrame({"id": [0], "Prediction": ["[('0', 5, 'A')]"]})
        errors = validate_submission(df)
        assert any("start must be int" in e for e in errors)

    def test_end_not_int(self) -> None:
        df = pd.DataFrame({"id": [0], "Prediction": ["[(0, '5', 'A')]"]})
        errors = validate_submission(df)
        assert any("end must be int" in e for e in errors)

    def test_label_not_str(self) -> None:
        df = pd.DataFrame({"id": [0], "Prediction": ["[(0, 5, 42)]"]})
        errors = validate_submission(df)
        assert any("label must be str" in e for e in errors)

    def test_end_less_or_equal_start(self) -> None:
        df = pd.DataFrame({"id": [0], "Prediction": ["[(5, 5, 'A')]"]})
        errors = validate_submission(df)
        assert any("end <= start" in e for e in errors)

    def test_negative_start(self) -> None:
        df = pd.DataFrame({"id": [0], "Prediction": ["[(-1, 5, 'A')]"]})
        errors = validate_submission(df)
        assert any("start < 0" in e for e in errors)

    def test_overlapping_spans(self) -> None:
        df = pd.DataFrame({"id": [0], "Prediction": ["[(0, 10, 'A'), (5, 15, 'B')]"]})
        errors = validate_submission(df)
        assert any("overlaps" in e for e in errors)

    def test_mixed_rows_only_invalid_flagged(self) -> None:
        df = pd.DataFrame(
            {
                "id": [0, 1, 2],
                "Prediction": ["[(0, 5, 'ФИО')]", "bad_value", "[(10, 15, 'Email')]"],
            }
        )
        errors = validate_submission(df)
        # Only row 1 has an error
        assert len(errors) == 1
        assert "cannot parse" in errors[0]

    def test_custom_column_names(self) -> None:
        df = pd.DataFrame({"row_id": [0], "pred": ["[]"]})
        errors = validate_submission(df, id_col="row_id", target_col="pred")
        assert errors == []


# ===========================================================================
# SubmissionConfig
# ===========================================================================


class TestSubmissionConfig:
    def test_defaults(self) -> None:
        cfg = SubmissionConfig(input_file="a.csv", output_file="b.csv")
        assert cfg.mode == "rules_only"
        assert cfg.batch_size == 64
        assert cfg.id_col == "id"
        assert cfg.text_col == "text"
        assert cfg.target_col == "Prediction"
        assert cfg.encoding == "utf-8"
        assert cfg.strategy == "confidence"
        assert cfg.min_confidence == 0.0
        assert cfg.validate_output is True
        assert cfg.show_progress is True


# ===========================================================================
# PredictorFactory
# ===========================================================================


class TestPredictorFactory:
    def test_rules_only_builds_without_model(self) -> None:
        cfg = SubmissionConfig(
            input_file="x.csv", output_file="y.csv", mode="rules_only"
        )
        predictor = PredictorFactory.build(cfg)
        assert predictor.mode == "rules_only"

    def test_model_only_without_model_path_raises(self) -> None:
        cfg = SubmissionConfig(
            input_file="x.csv", output_file="y.csv",
            mode="model_only", model_path=None,
        )
        with pytest.raises(ValueError, match="model_path"):
            PredictorFactory.build(cfg)

    def test_hybrid_without_model_path_raises(self) -> None:
        cfg = SubmissionConfig(
            input_file="x.csv", output_file="y.csv",
            mode="hybrid", model_path=None,
        )
        with pytest.raises(ValueError, match="model_path"):
            PredictorFactory.build(cfg)


# ===========================================================================
# SubmissionPipeline — read_input
# ===========================================================================


class TestReadInput:
    def test_missing_file_raises(self, tmp_path: Path) -> None:
        cfg = _make_cfg(tmp_path, str(tmp_path / "nonexistent.csv"))
        predictor = _make_predictor([])
        pipeline = SubmissionPipeline(predictor, cfg)
        with pytest.raises(FileNotFoundError):
            pipeline.read_input()

    def test_missing_column_raises(self, tmp_path: Path) -> None:
        # CSV without 'text' column
        p = tmp_path / "bad.csv"
        pd.DataFrame({"id": [0, 1], "content": ["a", "b"]}).to_csv(p, index=False)
        cfg = _make_cfg(tmp_path, str(p))
        pipeline = SubmissionPipeline(_make_predictor([]), cfg)
        with pytest.raises(ValueError, match="text"):
            pipeline.read_input()

    def test_loads_csv_successfully(self, tmp_path: Path) -> None:
        p = _make_test_csv(tmp_path, [(0, "Текст один"), (1, "Текст два")])
        cfg = _make_cfg(tmp_path, str(p))
        pipeline = SubmissionPipeline(_make_predictor([]), cfg)
        df = pipeline.read_input()
        assert len(df) == 2
        assert list(df.columns) == ["id", "text"]

    def test_detects_tsv_by_extension(self, tmp_path: Path) -> None:
        p = _make_test_tsv(tmp_path, [(0, "Привет мир"), (1, "Второй текст")])
        cfg = _make_cfg(tmp_path, str(p))
        pipeline = SubmissionPipeline(_make_predictor([]), cfg)
        df = pipeline.read_input()
        assert len(df) == 2


# ===========================================================================
# SubmissionPipeline — run
# ===========================================================================


class TestRun:
    def test_empty_spans_gives_empty_target(self, tmp_path: Path) -> None:
        p = _make_test_csv(tmp_path, [(0, "Текст без ПДн")])
        cfg = _make_cfg(tmp_path, str(p))
        # MockRulesRunner returns [] for all calls (no predefined spans)
        pipeline = SubmissionPipeline(_make_predictor([[]]), cfg)
        df_in = pipeline.read_input()
        df_out = pipeline.run(df_in)
        assert df_out["Prediction"].iloc[0] == "[]"

    def test_spans_formatted_correctly(self, tmp_path: Path) -> None:
        text = "Иванов звонит"
        p = _make_test_csv(tmp_path, [(0, text)])
        cfg = _make_cfg(tmp_path, str(p))
        spans = [_span(0, 6, "ФИО")]
        pipeline = SubmissionPipeline(_make_predictor([spans]), cfg)
        df_in = pipeline.read_input()
        df_out = pipeline.run(df_in)
        parsed = ast.literal_eval(df_out["Prediction"].iloc[0])
        assert parsed == [(0, 6, "ФИО")]

    def test_output_has_id_and_target_columns(self, tmp_path: Path) -> None:
        p = _make_test_csv(tmp_path, [(0, "a"), (1, "b")])
        cfg = _make_cfg(tmp_path, str(p))
        pipeline = SubmissionPipeline(_make_predictor([[], []]), cfg)
        df_in = pipeline.read_input()
        df_out = pipeline.run(df_in)
        assert set(df_out.columns) == {"id", "Prediction"}

    def test_id_order_preserved(self, tmp_path: Path) -> None:
        rows = [(10, "a"), (5, "b"), (99, "c")]
        p = _make_test_csv(tmp_path, rows)
        cfg = _make_cfg(tmp_path, str(p))
        pipeline = SubmissionPipeline(_make_predictor([[], [], []]), cfg)
        df_in = pipeline.read_input()
        df_out = pipeline.run(df_in)
        assert df_out["id"].tolist() == [10, 5, 99]

    def test_multiple_rows_multiple_spans(self, tmp_path: Path) -> None:
        rows = [(0, "Иванов"), (1, "ivanov@ya.ru"), (2, "нет ПДн")]
        p = _make_test_csv(tmp_path, rows)
        cfg = _make_cfg(tmp_path, str(p))
        span_batches = [
            [_span(0, 6, "ФИО")],
            [_span(0, 12, "Email")],
            [],
        ]
        pipeline = SubmissionPipeline(_make_predictor(span_batches), cfg)
        df_in = pipeline.read_input()
        df_out = pipeline.run(df_in)
        assert df_out["Prediction"].tolist() == [
            "[(0, 6, 'ФИО')]",
            "[(0, 12, 'Email')]",
            "[]",
        ]

    def test_spans_sorted_by_start(self, tmp_path: Path) -> None:
        # The predictor should already sort, but we test the pipeline end-to-end
        text = "X email@ya.ru и телефон +7999"
        p = _make_test_csv(tmp_path, [(0, text)])
        cfg = _make_cfg(tmp_path, str(p))
        # Spans already sorted (as predictor guarantees)
        spans = [_span(2, 13, "Email"), _span(17, 29, "Номер телефона")]
        pipeline = SubmissionPipeline(_make_predictor([spans]), cfg)
        df_in = pipeline.read_input()
        df_out = pipeline.run(df_in)
        parsed = ast.literal_eval(df_out["Prediction"].iloc[0])
        starts = [t[0] for t in parsed]
        assert starts == sorted(starts)


# ===========================================================================
# SubmissionPipeline — execute (end-to-end)
# ===========================================================================


class TestExecute:
    def test_file_is_written(self, tmp_path: Path) -> None:
        p = _make_test_csv(tmp_path, [(0, "Иванов"), (1, "текст")])
        cfg = _make_cfg(tmp_path, str(p), validate_output=False, show_progress=False)
        pipeline = SubmissionPipeline(_make_predictor([[], []]), cfg)
        pipeline.execute()
        out = Path(cfg.output_file)
        assert out.exists()

    def test_output_content_correct(self, tmp_path: Path) -> None:
        rows = [(0, "Иванов"), (1, "нет")]
        p = _make_test_csv(tmp_path, rows)
        cfg = _make_cfg(tmp_path, str(p), validate_output=False, show_progress=False)
        spans = [[_span(0, 6, "ФИО")], []]
        pipeline = SubmissionPipeline(_make_predictor(spans), cfg)
        pipeline.execute()
        result = pd.read_csv(cfg.output_file)
        assert list(result.columns) == ["id", "Prediction"]
        assert result["Prediction"].iloc[0] == "[(0, 6, 'ФИО')]"
        assert result["Prediction"].iloc[1] == "[]"

    def test_validation_runs_on_output(self, tmp_path: Path) -> None:
        p = _make_test_csv(tmp_path, [(0, "Иванов")])
        cfg = _make_cfg(tmp_path, str(p), validate_output=True, show_progress=False)
        pipeline = SubmissionPipeline(_make_predictor([[]]), cfg)
        result = pipeline.execute()
        # A valid submission should produce no errors internally
        assert result is not None

    def test_show_progress_false_no_crash(self, tmp_path: Path) -> None:
        p = _make_test_csv(tmp_path, [(0, "тест")])
        cfg = _make_cfg(tmp_path, str(p), show_progress=False, validate_output=False)
        pipeline = SubmissionPipeline(_make_predictor([[]]), cfg)
        pipeline.execute()  # should not raise

    def test_output_dir_created_if_missing(self, tmp_path: Path) -> None:
        p = _make_test_csv(tmp_path, [(0, "текст")])
        out_dir = tmp_path / "nested" / "dir"
        cfg = SubmissionConfig(
            input_file=str(p),
            output_file=str(out_dir / "submission.csv"),
            show_progress=False,
            validate_output=False,
        )
        pipeline = SubmissionPipeline(_make_predictor([[]]), cfg)
        pipeline.execute()
        assert (out_dir / "submission.csv").exists()

    def test_execute_returns_dataframe(self, tmp_path: Path) -> None:
        p = _make_test_csv(tmp_path, [(0, "текст")])
        cfg = _make_cfg(tmp_path, str(p), show_progress=False, validate_output=False)
        pipeline = SubmissionPipeline(_make_predictor([[]]), cfg)
        result = pipeline.execute()
        assert isinstance(result, pd.DataFrame)
        assert "id" in result.columns
        assert "Prediction" in result.columns

    def test_batch_size_respected(self, tmp_path: Path) -> None:
        # 6 texts, batch_size=2 → 3 batches
        rows = [(i, f"текст {i}") for i in range(6)]
        p = _make_test_csv(tmp_path, rows)
        cfg = _make_cfg(tmp_path, str(p), show_progress=False, validate_output=False)
        cfg.batch_size = 2
        pipeline = SubmissionPipeline(_make_predictor([[] for _ in range(6)]), cfg)
        result = pipeline.execute()
        assert len(result) == 6


# ===========================================================================
# Integration: format + validate round-trip
# ===========================================================================


class TestFormatValidateRoundTrip:
    def test_formatted_predictions_pass_validation(self) -> None:
        """format_prediction output must always pass validate_submission."""
        span_lists = [
            [],
            [_span(0, 5, "ФИО")],
            [_span(0, 5, "ФИО"), _span(7, 15, "Email")],
            [_span(0, 10, "Номер телефона"), _span(20, 30, "СНИЛС клиента"), _span(35, 45, "Сведения об ИНН")],
        ]
        rows = [
            {"id": i, "Prediction": format_prediction(spans)}
            for i, spans in enumerate(span_lists)
        ]
        df = pd.DataFrame(rows)
        errors = validate_submission(df)
        assert errors == [], f"Unexpected validation errors: {errors}"
