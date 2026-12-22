from concurrent.futures import ThreadPoolExecutor
import logging
import unittest

from fact_agent.yandex import pdf_reference_warnings


class PdfLoggingTests(unittest.TestCase):
    def test_scoped_warning_summary_and_exception_cleanup(self):
        log = logging.getLogger("pypdf._reader")
        initial = list(log.filters)
        message = "Ignoring wrong pointing object %s"
        with self.assertLogs(log, "WARNING") as captured:
            with self.assertRaises(ValueError):
                with pdf_reference_warnings():
                    for i in range(1000):
                        log.warning(message, i)
                    log.warning("Another warning")
                    log.error(message, "important error")
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        pool.submit(log.warning, message, "other thread").result()
                    raise ValueError("unreadable")
            log.warning(message, "later")
        self.assertEqual(list(log.filters), initial)
        self.assertEqual(len(captured.output), 6)
        for actual, expected in zip(captured.output, ["object 0","Another warning","important error",
                                                     "other thread","1000 invalid","later"]):
            self.assertIn(expected, actual)

    def test_single_warning_is_unchanged(self):
        log = logging.getLogger("pypdf._reader")
        with self.assertLogs(log, "WARNING") as captured:
            with pdf_reference_warnings():
                log.warning("Ignoring wrong pointing object 10")
        self.assertEqual(len(captured.output), 1)
