import unittest
from unittest.mock import Mock

from external_sources.wikimedia import WikimediaProvider


class TestWikimediaProvider(unittest.TestCase):

    def setUp(self):
        self.legacy_search = Mock(return_value=[
            {
                "title": "Mountain bicycle",
                "thumbnail": "https://example.com/thumb.jpg",
                "image_url": "https://example.com/image.jpg",
                "source_url": "https://commons.wikimedia.org/wiki/File:Bike",
                "license": "CC BY-SA 4.0",
                "artist": "Example Photographer",
                "attribution": "Photo by Example",
            }
        ])

        self.provider = WikimediaProvider(self.legacy_search)

    def test_provider_name(self):
        self.assertEqual(self.provider.name, "wikimedia")

    def test_normalizes_legacy_results(self):
        results = self.provider.search("mountain bicycle")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["provider"], "wikimedia")
        self.assertEqual(results[0]["title"], "Mountain bicycle")
        self.assertEqual(results[0]["license"], "CC BY-SA 4.0")

    def test_preserves_legacy_search_behavior(self):
        self.provider.search("strawberry", limit=5)

        self.legacy_search.assert_called_once_with(
            "strawberry",
            limit=5,
        )

    def test_empty_query_does_not_call_legacy_search(self):
        results = self.provider.search("  ")

        self.assertEqual(results, [])
        self.legacy_search.assert_not_called()

    def test_error_dictionary_is_propagated(self):
        self.legacy_search.return_value = {
            "error": "Wikimedia unavailable"
        }

        with self.assertRaises(RuntimeError):
            self.provider.search("bicycle")

    def test_invalid_response_is_rejected(self):
        self.legacy_search.return_value = None

        with self.assertRaises(ValueError):
            self.provider.search("bicycle")


    def test_preserves_public_domain_metadata(self):
        self.legacy_search.return_value = [
            {
                "title": "Public domain photograph",
                "thumbnail": "https://example.com/thumb.jpg",
                "image_url": "https://example.com/image.jpg",
                "source_url": (
                    "https://commons.wikimedia.org/wiki/File:Example.jpg"
                ),
                "license": "Public domain",
                "license_url": "",
                "artist": "Example Photographer",
                "attribution": "",
                "License": "pd",
                "UsageTerms": "Public domain",
            }
        ]

        results = self.provider.search("public domain photograph")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["license"], "Public domain")
        self.assertEqual(
            results[0]["provider_metadata"]["License"], "pd"
        )
        self.assertEqual(
            results[0]["provider_metadata"]["UsageTerms"],
            "Public domain",
        )


    def test_preserves_public_domain_metadata(self):
        self.legacy_search.return_value = [
            {
                "title": "Public domain photograph",
                "thumbnail": "https://example.com/thumb.jpg",
                "image_url": "https://example.com/image.jpg",
                "source_url": (
                    "https://commons.wikimedia.org/wiki/File:Example.jpg"
                ),
                "license": "Public domain",
                "license_url": "",
                "artist": "Example Photographer",
                "attribution": "",
                "License": "pd",
                "UsageTerms": "Public domain",
            }
        ]

        results = self.provider.search("public domain photograph")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["license"], "Public domain")
        self.assertEqual(
            results[0]["provider_metadata"]["License"], "pd"
        )
        self.assertEqual(
            results[0]["provider_metadata"]["UsageTerms"],
            "Public domain",
        )


if __name__ == "__main__":
    unittest.main()
