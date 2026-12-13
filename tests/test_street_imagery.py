import unittest
from unittest.mock import patch

import requests

from src.street_imagery import (
    download_kartaview_image,
    find_openable_kartaview_photos,
)


class FakeResponse:
    def __init__(self, status_code=200, body=b"", headers=None, payload=None):
        self.status_code = status_code
        self.body = body
        self.headers = headers or {}
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            error = requests.HTTPError(f"HTTP {self.status_code}")
            error.response = self
            raise error

    def json(self):
        return self.payload

    def iter_content(self, chunk_size):
        if self.body:
            yield self.body[:chunk_size]


class StreetImageryTests(unittest.TestCase):
    def test_connect_timeout_skips_host_and_finds_later_photo(self):
        candidates = [
            {"id": "slow", "image_urls": ["https://storage13.openstreetcam.org/slow.jpg"]},
            {"id": "working", "image_urls": ["https://cdn.kartaview.org/working.jpg"]},
        ]
        working = FakeResponse(
            body=b"\xff\xd8\xff" + b"fake-jpeg-data",
            headers={"Content-Type": "image/jpeg"},
        )

        with patch("src.street_imagery.find_nearby_photos", return_value=candidates):
            with patch(
                "src.street_imagery.requests.get",
                side_effect=[requests.ConnectTimeout("connect timeout"), working],
            ) as get:
                with self.assertLogs("src.street_imagery", level="WARNING") as logs:
                    photos = find_openable_kartaview_photos(43.65, -79.38)

        self.assertEqual([photo["id"] for photo in photos], ["working"])
        self.assertEqual(get.call_count, 2)
        self.assertIn("storage13.openstreetcam.org/slow.jpg", logs.output[0])

    def test_lists_openable_photo_after_first_url_fails(self):
        metadata = FakeResponse(payload={"result": {"data": [{
            "id": "photo-1",
            "lat": 43.65,
            "lng": -79.38,
            "imageProcUrl": "https://cdn.kartaview.org/first.jpg",
            "imageThUrl": "https://cdn.kartaview.org/fallback_th.jpg",
        }]}})
        failed = FakeResponse(status_code=503)
        working = FakeResponse(
            body=b"\xff\xd8\xff" + b"fake-jpeg-data",
            headers={"Content-Type": "image/jpeg"},
        )

        with patch("src.street_imagery.requests.get", side_effect=[metadata, failed, working]) as get:
            with self.assertLogs("src.street_imagery", level="WARNING") as logs:
                photos = find_openable_kartaview_photos(43.65, -79.38)

        self.assertEqual(len(photos), 1)
        self.assertEqual(photos[0]["view_url"], "https://cdn.kartaview.org/fallback_th.jpg")
        self.assertEqual(photos[0]["image_urls"][0], photos[0]["view_url"])
        self.assertNotIn("preview_bytes", photos[0])
        self.assertIn("https://cdn.kartaview.org/first.jpg", logs.output[0])
        self.assertIn("http_status=503", logs.output[0])
        self.assertEqual(get.call_args_list[1].args[0], "https://cdn.kartaview.org/first.jpg")
        self.assertEqual(get.call_args_list[2].args[0], "https://cdn.kartaview.org/fallback_th.jpg")

    def test_full_download_falls_back_after_first_url_fails(self):
        photo = {
            "image_urls": [
                "https://cdn.kartaview.org/first.jpg",
                "https://cdn.kartaview.org/fallback_th.jpg",
            ]
        }
        failed = FakeResponse(status_code=404)
        failed_retry = FakeResponse(status_code=404)
        working = FakeResponse(
            body=b"\xff\xd8\xff" + b"fake-jpeg-data",
            headers={"Content-Type": "image/jpeg"},
        )

        with patch("src.street_imagery.requests.get", side_effect=[failed, failed_retry, working]) as get:
            with self.assertLogs("src.street_imagery", level="WARNING") as logs:
                image_bytes, image_type = download_kartaview_image(photo)

        self.assertTrue(image_bytes.startswith(b"\xff\xd8\xff"))
        self.assertEqual(image_type, "image/jpeg")
        self.assertIn("http_status=404", logs.output[0])
        self.assertEqual(get.call_args_list[0].args[0], "https://cdn.kartaview.org/first.jpg")
        self.assertEqual(get.call_args_list[1].args[0], "https://cdn.kartaview.org/first.jpg")
        self.assertEqual(get.call_args_list[2].args[0], "https://cdn.kartaview.org/fallback_th.jpg")


if __name__ == "__main__":
    unittest.main()
