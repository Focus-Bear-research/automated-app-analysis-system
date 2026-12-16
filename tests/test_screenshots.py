import io

import pytest
from PIL import Image, UnidentifiedImageError

from scrapers import screenshots
from scrapers.screenshots import (
    CHROME_SIZE_SUFFIX,
    MAX_IMAGE_SIDE_PIXELS,
    MAX_SCREENSHOTS_PER_APP,
    app_directory,
    parse_chrome_store_page,
    saved_screenshots,
    screenshot_row,
    screenshot_urls,
    shrink_to_jpeg,
)

APP_KEY = "play:com.example.app"


def png_bytes(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGBA", (width, height), "red").save(buffer, format="PNG")
    return buffer.getvalue()


def test_chrome_page_gives_each_gallery_image_once_at_a_readable_size():
    html = ('<div data-media-url="https://lh3.googleusercontent.com/a"></div>'
            '<div data-media-url="https://lh3.googleusercontent.com/b"></div>'
            '<div data-media-url="https://lh3.googleusercontent.com/a"></div>')
    assert parse_chrome_store_page(html) == [f"https://lh3.googleusercontent.com/a{CHROME_SIZE_SUFFIX}",
                                             f"https://lh3.googleusercontent.com/b{CHROME_SIZE_SUFFIX}"]


def test_only_the_first_screenshots_are_kept(monkeypatch):
    monkeypatch.setitem(screenshots.URL_FETCHER_BY_PREFIX, "play:", lambda package_id: [f"https://img/{package_id}/{n}" for n in range(9)])
    urls = screenshot_urls(APP_KEY)
    assert len(urls) == MAX_SCREENSHOTS_PER_APP
    assert urls[0] == "https://img/com.example.app/0"


def test_an_app_from_an_unknown_store_is_an_error():
    with pytest.raises(ValueError):
        screenshot_urls("amazon:B00X")


def test_images_are_shrunk_and_saved_as_jpeg():
    image = Image.open(io.BytesIO(shrink_to_jpeg(png_bytes(3000, 1500))))
    assert image.format == "JPEG"
    assert max(image.size) == MAX_IMAGE_SIDE_PIXELS


def test_bytes_that_are_not_an_image_are_rejected():
    with pytest.raises(UnidentifiedImageError):
        shrink_to_jpeg(b"<html>blocked</html>")


def test_an_app_already_downloaded_is_not_fetched_again(tmp_path, monkeypatch):
    directory = app_directory(APP_KEY, tmp_path)
    directory.mkdir(parents=True)
    (directory / "0.jpg").write_bytes(shrink_to_jpeg(png_bytes(10, 10)))
    monkeypatch.setattr(screenshots, "download_screenshots", lambda *_: pytest.fail("should not download"))
    assert screenshot_row(APP_KEY, tmp_path, refresh=False) == {"app_key": APP_KEY, "screenshot_count": 1, "error": ""}


def test_a_failed_fetch_records_the_error_and_keeps_earlier_screenshots(tmp_path, monkeypatch):
    def fail(*_):
        raise ValueError("store said no")

    monkeypatch.setattr(screenshots, "download_screenshots", fail)
    monkeypatch.setattr(screenshots, "RETRY_PAUSE_SECONDS", 0)
    row = screenshot_row(APP_KEY, tmp_path, refresh=False)
    assert row["screenshot_count"] == 0
    assert "store said no" in row["error"]
    assert saved_screenshots(APP_KEY, tmp_path) == []
