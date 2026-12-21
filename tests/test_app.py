"""Run with python -m unittest discover -s tests -v after training."""
import unittest
from unittest.mock import patch

import pandas as pd

from app import app, bundle, features

KEYS = [field["key"] for field in features]


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_get(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Model ready", response.data)
        self.assertNotIn(b'id="prediction-class"', response.data)

    def test_valid_different_species_match_python(self):
        for example in bundle["report"]["examples"]:
            with self.subTest(species=example["known"]):
                values = example["values"]
                row = pd.DataFrame([values], columns=bundle["feature_order"])
                expected = bundle["labels"][int(bundle["model"].predict(row)[0])]
                response = self.client.post("/", data=dict(zip(KEYS, values)))
                self.assertEqual(response.status_code, 200)
                self.assertIn(f'Iris {expected}'.encode(), response.data)
                self.assertIn(b'id="prediction-class"', response.data)
                self.assertIn(b'id="submitted-values"', response.data)
                self.assertEqual(expected, example["known"])

    def test_invalid_requests_never_predict(self):
        base = dict(zip(KEYS, [4.4, 3.0, 1.3, 0.2]))
        for key, bad, message in [
            ("sepal_length", "", "Enter a measurement."),
            ("sepal_width", "abc", "Enter a valid number."),
            ("petal_length", "99", "Enter a value from 1 to 7 cm."),
            ("petal_width", "NaN", "Enter a finite number."),
            ("petal_width", "inf", "Enter a finite number."),
        ]:
            with self.subTest(field=key, value=bad):
                with patch.object(bundle["model"], "predict", side_effect=AssertionError("Invalid input must not call predict")) as predict:
                    response = self.client.post("/", data={**base, key: bad})
                    self.assertEqual(response.status_code, 200)
                    self.assertIn(message.encode(), response.data)
                    self.assertIn(f'id="{key}-error"'.encode(), response.data)
                    self.assertNotIn(b'id="prediction-class"', response.data)
                    self.assertIn(b"Prediction paused", response.data)
                    predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
