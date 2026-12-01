import unittest
from unittest.mock import Mock

from external_sources.flickr import FlickrProvider


class TestFlickrProvider(unittest.TestCase):

    def setUp(self):
        self.session = Mock()
        self.provider = FlickrProvider(
            api_key="test-api-key",
            session=self.session,
        )

        self.session.get.side_effect = [
            Mock(
                json=Mock(return_value={
                    "stat": "ok",
                    "licenses": {
                        "license": [
                            {
                                "id": 4,
                                "name": "CC BY 2.0",
                                "url": (
                                    "https://creativecommons.org/licenses/by/2.0/"
                                ),
                            }
                        ]
                    },
                }),
                raise_for_status=Mock(),
            ),
            Mock(
                json=Mock(return_value={
                    "stat": "ok",
                    "photos": {
                        "photo": [
                            {
                                "id": "123",
                                "owner": "owner-456",
                                "ownername": "Example Photographer",
                                "title": "Mountain bicycle",
                                "license": "4",
                                "url_m": "https://example.com/thumb.jpg",
                                "url_l": "https://example.com/image.jpg",
                                "dateupload": "1700000000",
                            }
                        ]
                    },
                }),
                raise_for_status=Mock(),
            ),
        ]

    def test_provider_name(self):
        self.assertEqual(self.provider.name, "flickr")

    def test_normalizes_search_results_and_preserves_license_id(self):
        results = self.provider.search("mountain bicycle", limit=5)

        self.assertEqual(len(results), 1)
        item = results[0]

        self.assertEqual(item["provider"], "flickr")
        self.assertEqual(item["provider_asset_id"], "123")
        self.assertEqual(item["title"], "Mountain bicycle")
        self.assertEqual(item["artist"], "Example Photographer")
        self.assertEqual(item["license"], "CC BY 2.0")
        self.assertEqual(
            item["license_url"],
            "https://creativecommons.org/licenses/by/2.0/",
        )
        self.assertEqual(
            item["provider_metadata"]["flickr_license_id"], "4"
        )

    def test_search_uses_requested_limit(self):
        self.provider.search("bicycle", limit=5)

        search_call = self.session.get.call_args_list[1]
        self.assertEqual(search_call.kwargs["params"]["per_page"], 5)

    def test_empty_query_does_not_call_api(self):
        provider = FlickrProvider(api_key="test", session=self.session)

        self.assertEqual(provider.search("   "), [])
        self.session.get.assert_not_called()

    def test_missing_api_key_skips_search(self):
        provider = FlickrProvider(api_key="", session=self.session)

        self.assertEqual(provider.search("bicycle"), [])
        self.session.get.assert_not_called()

    def test_missing_image_url_is_skipped(self):
        self.session.get.side_effect = [
            Mock(
                json=Mock(return_value={
                    "stat": "ok",
                    "licenses": {"license": []},
                }),
                raise_for_status=Mock(),
            ),
            Mock(
                json=Mock(return_value={
                    "stat": "ok",
                    "photos": {
                        "photo": [
                            {"id": "invalid"},
                            {
                                "id": "valid",
                                "owner": "owner",
                                "url_m": "https://example.com/image.jpg",
                            },
                        ]
                    },
                }),
                raise_for_status=Mock(),
            ),
        ]

        results = self.provider.search("bicycle")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["provider_asset_id"], "valid")

    def test_license_catalogue_is_cached_per_instance(self):
        self.session.get.side_effect = [
            Mock(
                json=Mock(return_value={
                    "stat": "ok",
                    "licenses": {
                        "license": [
                            {
                                "id": 4,
                                "name": "CC BY 2.0",
                                "url": "https://creativecommons.org/licenses/by/2.0/",
                            }
                        ]
                    },
                }),
                raise_for_status=Mock(),
            ),
            Mock(
                json=Mock(return_value={
                    "stat": "ok",
                    "photos": {"photo": []},
                }),
                raise_for_status=Mock(),
            ),
            Mock(
                json=Mock(return_value={
                    "stat": "ok",
                    "photos": {"photo": []},
                }),
                raise_for_status=Mock(),
            ),
        ]

        self.provider.search("first")
        self.provider.search("second")

        # One licence-catalogue request and two photo-search requests.
        self.assertEqual(self.session.get.call_count, 3)

    def test_api_failure_is_propagated(self):
        self.session.get.side_effect = RuntimeError("API unavailable")

        with self.assertRaises(RuntimeError):
            self.provider.search("bicycle")


if __name__ == "__main__":
    unittest.main()
