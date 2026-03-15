"""Integration test: RegexDetector → PiiPipeline → Masker."""

import pytest
from src.pipeline.pipeline import PiiPipeline
from src.rules.regex_detector import RegexDetector


@pytest.fixture()
def pipeline() -> PiiPipeline:
    return PiiPipeline(detectors=[RegexDetector()], confidence_threshold=0.0)


class TestPipelineIntegration:
    def test_mask_phone_in_text(self, pipeline: PiiPipeline) -> None:
        text = "Наш менеджер Алексей ответит на +7 (495) 123-45-67"
        result = pipeline.mask(text)
        assert "[PHONE_0]" in result.masked_text
        assert "+7" not in result.masked_text

    def test_detect_spans_format(self, pipeline: PiiPipeline) -> None:
        text = "Пишите на support@company.ru"
        spans = pipeline.detect_spans(text)
        assert len(spans) == 1
        start, end, category = spans[0]
        assert category == "EMAIL"
        assert text[start:end] == "support@company.ru"

    def test_empty_text_returns_empty(self, pipeline: PiiPipeline) -> None:
        spans = pipeline.detect_spans("")
        assert spans == []

    def test_no_pii_returns_empty(self, pipeline: PiiPipeline) -> None:
        spans = pipeline.detect_spans("В лесу родилась ёлочка, в лесу она росла.")
        assert spans == []
