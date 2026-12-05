"""Focused regression tests for vault Magic Code detection."""

import unittest

from agent.vault_login_classifier import LoginControl, classify_otp_controls


class MagicCodeRegressionTests(unittest.TestCase):
    def test_magic_code_identifier_is_otp(self):
        control = LoginControl.from_dict({"index": 1, "type": "text", "name": "magicCode"})

        result = classify_otp_controls([control])

        self.assertEqual([(item.control, item.score, item.token) for item in result],
                         [(control, 70, "one-time-code")])

    def test_magic_code_label_is_otp(self):
        control = LoginControl.from_dict({"index": 0, "type": "text", "label": "Magic Code"})

        result = classify_otp_controls([control])

        self.assertEqual([(item.control, item.score, item.token) for item in result],
                         [(control, 70, "one-time-code")])

    def test_unrelated_codes_are_not_otp(self):
        for label in ("Code", "Promo Code", "Postal Code", "Card Code", "CVV"):
            with self.subTest(label=label):
                control = LoginControl.from_dict({"type": "text", "label": label})
                self.assertEqual(classify_otp_controls([control]), [])

    def test_magic_code_in_promotional_or_checkout_context_is_not_otp(self):
        for attrs in (
            {"label": "Magic Code promo code"},
            {"label": "Enter your Magic Code discount"},
            {"name": "couponMagicCode", "label": "Magic Code"},
            {"name": "gift_card_magic_code"},
            {"label": "Magic Code for checkout"},
            {"label": "Magic Code promo verification code"},
        ):
            with self.subTest(attrs=attrs):
                self.assertEqual(classify_otp_controls([LoginControl.from_dict({"type": "text", **attrs})]), [])

    def test_magic_code_must_be_a_distinct_phrase(self):
        for name in ("premagicCode", "magicCodeSuffix"):
            with self.subTest(name=name):
                control = LoginControl.from_dict({"type": "text", "name": name})
                self.assertEqual(classify_otp_controls([control]), [])

    def test_magic_code_does_not_expand_accepted_control_types(self):
        control = LoginControl.from_dict({"type": "select", "label": "Magic Code"})
        self.assertEqual(classify_otp_controls([control]), [])

    def test_existing_otp_patterns_and_autocomplete_remain_supported(self):
        for attrs, expected_score in (
            ({"type": "text", "label": "Verification Code"}, 70),
            ({"type": "tel", "name": "otp"}, 70),
            ({"type": "number", "label": "Authentication code"}, 70),
            ({"type": "text", "autocomplete": "one-time-code"}, 100),
        ):
            with self.subTest(attrs=attrs):
                control = LoginControl.from_dict(attrs)
                result = classify_otp_controls([control])
                self.assertEqual([(item.control, item.score, item.token) for item in result],
                                 [(control, expected_score, "one-time-code")])


if __name__ == "__main__":
    unittest.main()
