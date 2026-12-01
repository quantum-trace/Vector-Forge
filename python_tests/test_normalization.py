import unittest

from external_sources.normalization import normalize_image_result


class TestImageNormalization(unittest.TestCase):

    def test_normalizes_complete_result(self):
        item = {
            "provider_asset_id": "abc123",
            "title": "Mountain bicycle",
            "thumbnail": "https://example.com/thumb.jpg",
            "image_url": "https://example.com/image.jpg",
            "source_url": "https://example.com/source",
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "artist": "Example Photographer",
            "attribution": "Photo by Example",
        }

        result = normalize_image_result("openverse", item)

        self.assertEqual(result["provider"], "openverse")
        self.assertEqual(result["provider_asset_id"], "abc123")
        self.assertEqual(result["title"], "Mountain bicycle")
        self.assertEqual(result["license"], "CC BY 4.0")

    def test_missing_optional_metadata_uses_defaults(self):
        result = normalize_image_result(
            "openverse",
            {"image_url": "https://example.com/image.jpg"},
        )

        self.assertEqual(result["title"], "Untitled image")
        self.assertEqual(result["license"], "Unknown")
        self.assertEqual(result["artist"], "Not specified")
        self.assertEqual(result["attribution"], "")

    def test_thumbnail_falls_back_to_image_url(self):
        result = normalize_image_result(
            "wikimedia",
            {"image_url": "https://example.com/image.jpg"},
        )

        self.assertEqual(
            result["thumbnail"],
            "https://example.com/image.jpg",
        )

    def test_provider_specific_metadata_is_preserved(self):
        result = normalize_image_result(
            "openverse",
            {
                "image_url": "https://example.com/image.jpg",
                "source_provider": "example",
                "extra_field": "preserve-me",
            },
        )

        self.assertEqual(
            result["provider_metadata"]["source_provider"],
            "example",
        )
        self.assertEqual(
            result["provider_metadata"]["extra_field"],
            "preserve-me",
        )

    def test_missing_image_url_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_image_result("openverse", {"title": "No image"})

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(TypeError):
            normalize_image_result("openverse", "invalid")

    def test_invalid_provider_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_image_result("", {"image_url": "https://example.com/image.jpg"})


if __name__ == "__main__":
    unittest.main()
