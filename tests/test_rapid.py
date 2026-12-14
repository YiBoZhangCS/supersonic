import unittest

from supersonic.rapid import CORPUS, PROFILES, validate, validate_report


class Rapid(unittest.TestCase):
    def test_full_corpus(self):
        m = dict(
            train=96002, test=337, frames=33760270, diagnostic=False, sha256=CORPUS
        )
        validate(m)
        for k, v in [("train", 1000), ("diagnostic", True), ("sha256", "bad")]:
            with self.assertRaises(ValueError):
                validate({**m, k: v})
        self.assertEqual(PROFILES["full"], (320000, 5000, 250000))
        self.assertEqual(PROFILES["rapid"], (40000, 10000, 31250))

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            validate_report([], 10000, "test")
