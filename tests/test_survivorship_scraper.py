import httpx
import pytest

from scripts.survivorship_scraper import (
    STATUS_DEFUNCT,
    STATUS_OPERATIONAL,
    STATUS_UNKNOWN,
    STORE_APP_STORE,
    STORE_CHROME_WEB_STORE,
    STORE_GOOGLE_PLAY,
    check_app,
)

PLAY_URL = "https://play.google.com/store/apps/details?id=com.example"
IOS_URL = "https://itunes.apple.com/gb/app/example/id123456?mt=8"
CHROME_URL = "https://chrome.google.com/webstore/detail/example/abcdefghijklmnop"
CHROME_REMOVED_URL = "https://chromewebstore.google.com/detail/empty-title/abcdefghijklmnop"
CHROME_LIVE_URL = "https://chromewebstore.google.com/detail/example/abcdefghijklmnop"


def client_answering(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def check(store: str, url: object, handler) -> str:
    with client_answering(handler) as client:
        return check_app(client, store, url, retry_wait_seconds=0).status


@pytest.mark.parametrize(("status_code", "expected"), [
    (200, STATUS_OPERATIONAL), (404, STATUS_DEFUNCT), (429, STATUS_UNKNOWN), (503, STATUS_UNKNOWN),
])
def test_google_play_status(status_code, expected):
    assert check(STORE_GOOGLE_PLAY, PLAY_URL, lambda request: httpx.Response(status_code)) == expected


@pytest.mark.parametrize(("result_count", "expected"), [(1, STATUS_OPERATIONAL), (0, STATUS_DEFUNCT)])
def test_app_store_uses_the_lookup_api(result_count, expected):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/lookup"
        assert request.url.params["id"] == "123456"
        assert request.url.params["country"] == "gb"
        return httpx.Response(200, json={"resultCount": result_count})

    assert check(STORE_APP_STORE, IOS_URL, handler) == expected


@pytest.mark.parametrize(("redirect_target", "expected"), [
    (CHROME_LIVE_URL, STATUS_OPERATIONAL), (CHROME_REMOVED_URL, STATUS_DEFUNCT),
])
def test_chrome_web_store_detects_the_removed_placeholder(redirect_target, expected):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "chrome.google.com":
            return httpx.Response(301, headers={"location": redirect_target})
        return httpx.Response(200)

    assert check(STORE_CHROME_WEB_STORE, CHROME_URL, handler) == expected


def test_network_errors_are_unknown_not_defunct():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    assert check(STORE_GOOGLE_PLAY, PLAY_URL, handler) == STATUS_UNKNOWN


@pytest.mark.parametrize("url", [None, float("nan"), "not a url"])
def test_missing_url_is_unknown(url):
    assert check(STORE_GOOGLE_PLAY, url, lambda request: httpx.Response(200)) == STATUS_UNKNOWN


def test_unrecognised_store_is_unknown():
    assert check("Amazon Appstore", PLAY_URL, lambda request: httpx.Response(200)) == STATUS_UNKNOWN
