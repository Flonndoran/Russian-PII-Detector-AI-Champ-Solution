"""Unit tests for regex-based PII detector."""

import pytest
from src.rules.regex_detector import RegexDetector
from src.schema.categories import PiiCategory


@pytest.fixture()
def detector() -> RegexDetector:
    return RegexDetector()


class TestRegexDetector:
    def test_phone_detected(self, detector: RegexDetector) -> None:
        text = "Позвоните по номеру +7 999 123-45-67 завтра"
        entities = detector.detect(text)
        phones = [e for e in entities if e.category == PiiCategory.PHONE]
        assert len(phones) == 1
        assert phones[0].text.startswith("+7")

    def test_email_detected(self, detector: RegexDetector) -> None:
        text = "Пишите на user@example.com по всем вопросам"
        entities = detector.detect(text)
        emails = [e for e in entities if e.category == PiiCategory.EMAIL]
        assert len(emails) == 1
        assert "example.com" in emails[0].text

    def test_no_false_positive_plain_text(self, detector: RegexDetector) -> None:
        text = "Привет! Как дела? Всё хорошо."
        entities = detector.detect(text)
        assert entities == []

    def test_returns_empty_for_empty_string(self, detector: RegexDetector) -> None:
        assert detector.detect("") == []

    def test_span_offsets_correct(self, detector: RegexDetector) -> None:
        text = "email: test@mail.ru end"
        entities = detector.detect(text)
        for e in entities:
            assert text[e.start : e.end] == e.text

    def test_ip_detected(self, detector: RegexDetector) -> None:
        text = "Сервер доступен по адресу 192.168.1.1 порт 8080"
        entities = detector.detect(text)
        ips = [e for e in entities if e.category == PiiCategory.IP_ADDRESS]
        assert len(ips) == 1
        assert ips[0].text == "192.168.1.1"
