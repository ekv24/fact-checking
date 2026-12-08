"""Regression cases for interrupted checks, quote coverage and paid retry."""
import os
import unittest
from unittest.mock import patch

from app import adapter
from test_app_screen import ScreenCase


class Review05Adapter(unittest.TestCase):
    def test_interruption_reason_does_not_replace_agent_gap(self):
        # Agent: model failed during review (StageError -> gap neuraldeep_http_500),
        # one of three searches in the same round got 429, others returned results.
        card = {"status": "incomplete", "gap": "neuraldeep_http_500",
                "trace": [{"steps": [{"operation": "search", "status": "http_429"},
                                     {"operation": "search", "status": "ok"}]}]}
        self.assertEqual(adapter.card_reason(card), "техническая ошибка")
        self.assertEqual(adapter.card_reason(card | {"gap": "pages_unavailable"}), "часть найденных страниц не открылась")


class Review05Screen(ScreenCase):
    def open_report(self, cards, *, status="partial", text="новость"):
        self.login()
        self.click("Инфляция в 2024 и 2025")
        state = self.app.session_state
        state.report = {"status": status, "cards": cards}
        state.example, state.report_text, state.params = None, text, {"hosts": ["cbr.ru"]}
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def test_interrupted_card_does_not_claim_agent_judged_counterevidence(self):
        # Interrupted check: the agent never assessed sufficiency, there is no verdict.
        card = {"kind": "fact", "status": "incomplete", "gap": "pages_unavailable", "quote": "новость",
                "evidence": [{"stance": "refutes", "quote": "против", "direct": True, "covers_conditions": True}]}
        self.open_report([card])
        warnings = [w.value for w in self.app.tabs[0].warning]
        self.assertFalse(any("агент не счёл их достаточными для вердикта" in w for w in warnings), warnings)

    def test_conflicting_supports_quote_keeps_its_coverage_warning(self):
        card = {"kind": "fact", "verdict": "insufficient_data", "gap": "conflicting_evidence",
                "evidence": [{"stance": "supports", "quote": "за, но частично", "covers_conditions": False},
                             {"stance": "refutes", "quote": "против", "covers_conditions": True}]}
        self.open_report([card], status="completed")
        main = self.app.tabs[0]
        self.assertIn("Цитата покрывает не все условия тезиса", [w.value for w in main.warning])


    def test_paid_retry_not_offered_when_ui_says_retry_cannot_help(self):
        def interrupted(code):
            return {"kind": "fact", "status": "incomplete", "gap": "incomplete_search",
                    "trace": [{"steps": [{"operation": "search", "status": code}]}]}

        cards = [interrupted("http_401"), interrupted("http_403"), {"kind": "fact", "verdict": "supports"}]
        with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test"):
            self.open_report(cards)
            self.assertIn("Почему: поиск не принял ключ доступа — повтор не поможет, сообщите тому, кто запустил сервис.",
                          [t.value for t in self.app.tabs[0].text])
            self.assertFalse(any(b.label.startswith("Повторить") for b in self.app.button))

            self.app.session_state.report = {"status": "partial", "cards": cards + [interrupted("http_429")]}
            self.app.run()
            self.assertIn("Почему: поиск временно ограничил запросы — повторите через несколько минут.",
                          [t.value for t in self.app.tabs[-3].text])
            self.assertFalse(next(b for b in self.app.button if b.label == "Повторить (платно)").disabled)

            self.app.session_state.example = "saved"
            self.app.run()
            self.assertFalse(any(b.label.startswith("Повторить") for b in self.app.button))

    def test_source_caption_is_plain_escaped_html(self):
        self.open_report([{"kind": "fact", "evidence": [
            {"url": "https://www.example.test/(www.evil.test)"},
            {"source_id": 'www.fallback.test <a href="https://evil.test">link</a>'}
        ]}])
        quotes = self.app.tabs[1]
        sources = [element.proto.body for element in quotes.get("html")]
        self.assertIn("example.test/(www.evil.test)", sources[0])
        self.assertIn("fallback.test &lt;a href=&quot;https://evil.test&quot;&gt;link&lt;/a&gt;", sources[1])
        for source in sources:
            self.assertNotIn("<a ", source)
            self.assertNotIn("www.example", source)
            self.assertNotIn("www.fallback", source)
        self.assertEqual(len(quotes.get("link_button")), 1)
        self.assertEqual(quotes.get("link_button")[0].proto.url, "https://www.example.test/(www.evil.test)")


if __name__ == "__main__":
    unittest.main()
