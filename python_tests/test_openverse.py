import unittest
from unittest.mock import Mock

from external_sources.openverse import OpenverseProvider


class TestOpenverseProvider(unittest.TestCase):

    def setUp(self):
        self.session = Mock()
        self.provider = OpenverseProvider(session=self.session)

    def test_normalizes_api_results(self):
        self.session.get.return_value.json.return_value = {
            "results": [
                {
                    "id": "image-123",
                    "title": "Mountain bicycle",
                    "url": "https://example.com/image.jpg",
                    "thumbnail": "https://example.com/thumb.jpg",
                    "foreign_landing_url": "https://example.com/source",
                    "creator": "Example Photographer",
                    "license": "by",
                    "license_version": "4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "attribution": "Photo by Example Photographer",
                    "provider": "example",
                }
            ]
        }

        results = self.provider.search("mountain bicycle", limit=5)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["provider"], "openverse")
        self.assertEqual(results[0]["provider_asset_id"], "image-123")
        self.assertEqual(results[0]["title"], "Mountain bicycle")
        self.assertEqual(results[0]["artist"], "Example Photographer")
        self.assertEqual(results[0]["license"], "by 4.0")
        self.assertEqual(
            results[0]["source_url"],
            "https://example.com/source",
        )

    def test_respects_requested_limit(self):
        self.session.get.return_value.json.return_value = {
            "results": [
                {"id": str(i), "url": f"https://example.com/{i}.jpg"}
                for i in range(10)
            ]
        }

        results = self.provider.search("bicycle", limit=3)

        self.assertEqual(len(results), 3)
        self.assertEqual(
            self.session.get.call_args.kwargs["params"]["page_size"],
            3,
        )

    def test_empty_query_does_not_call_api(self):
        results = self.provider.search("   ")

        self.assertEqual(results, [])
        self.session.get.assert_not_called()

    def test_api_error_is_propagated(self):
        self.session.get.return_value.raise_for_status.side_effect = (
            RuntimeError("API unavailable")
        )

        with self.assertRaises(RuntimeError):
            self.provider.search("bicycle")

    def test_missing_image_url_is_skipped(self):
        self.session.get.return_value.json.return_value = {
            "results": [
                {"id": "invalid-image"},
                {
                    "id": "valid-image",
                    "url": "https://example.com/valid.jpg",
                },
            ]
        }

        results = self.provider.search("bicycle")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["provider_asset_id"], "valid-image")


if __name__ == "__main__":
    unittest.main()
