import unittest
from unittest.mock import Mock

from external_sources.search import search_external_images


class TestExternalSearch(unittest.TestCase):

    def test_merges_results_from_multiple_providers(self):
        wikimedia = Mock()
        wikimedia.name = "wikimedia"
        wikimedia.search.return_value = [
            {"image_url": "https://example.com/a.jpg", "title": "A"},
            {"image_url": "https://example.com/b.jpg", "title": "B"},
        ]

        openverse = Mock()
        openverse.name = "openverse"
        openverse.search.return_value = [
            {"image_url": "https://example.org/c.jpg", "title": "C"},
        ]

        report = search_external_images(
            "mountain bicycle",
            [wikimedia, openverse],
            limit=3,
        )

        self.assertEqual(len(report["results"]), 3)
        self.assertEqual(
            [item["provider"] for item in report["results"]],
            ["wikimedia", "openverse", "wikimedia"],
        )
        self.assertEqual(report["provider_errors"], {})

    def test_one_provider_failure_does_not_break_others(self):
        failing = Mock()
        failing.name = "wikimedia"
        failing.search.side_effect = RuntimeError("API unavailable")

        working = Mock()
        working.name = "openverse"
        working.search.return_value = [
            {"image_url": "https://example.org/image.jpg"},
        ]

        report = search_external_images(
            "bicycle",
            [failing, working],
            limit=5,
        )

        self.assertEqual(len(report["results"]), 1)
        self.assertIn("wikimedia", report["provider_errors"])
        self.assertEqual(report["results"][0]["provider"], "openverse")

    def test_duplicate_urls_are_removed_across_providers(self):
        first = Mock()
        first.name = "wikimedia"
        first.search.return_value = [
            {"image_url": "https://example.com/image.jpg?width=480"},
        ]

        second = Mock()
        second.name = "openverse"
        second.search.return_value = [
            {"image_url": "https://example.com/image.jpg?width=800"},
        ]

        report = search_external_images(
            "bicycle",
            [first, second],
            limit=5,
        )

        self.assertEqual(len(report["results"]), 1)

    def test_global_result_limit_is_respected(self):
        provider = Mock()
        provider.name = "wikimedia"
        provider.search.return_value = [
            {"image_url": f"https://example.com/{i}.jpg"}
            for i in range(5)
        ]

        report = search_external_images(
            "bicycle",
            [provider],
            limit=2,
        )

        self.assertEqual(len(report["results"]), 2)

    def test_empty_query_returns_empty_report(self):
        provider = Mock()
        provider.name = "wikimedia"

        report = search_external_images(
            "   ",
            [provider],
        )

        self.assertEqual(report["results"], [])
        self.assertEqual(report["provider_errors"], {})
        provider.search.assert_not_called()

    def test_invalid_provider_response_is_isolated(self):
        invalid = Mock()
        invalid.name = "wikimedia"
        invalid.search.return_value = "not a list"

        working = Mock()
        working.name = "openverse"
        working.search.return_value = [
            {"image_url": "https://example.org/image.jpg"},
        ]

        report = search_external_images(
            "bicycle",
            [invalid, working],
        )

        self.assertEqual(len(report["results"]), 1)
        self.assertIn("wikimedia", report["provider_errors"])


if __name__ == "__main__":
    unittest.main()
