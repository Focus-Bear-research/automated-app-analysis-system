import httpx
import pytest

from etl import scrape_websites

PAGE = "<html><head><title>Focus app</title></head><body><p>Blocks distracting sites.</p></body></html>"


def client_with(handler):
    real_client = httpx.Client

    def make_client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **{k: v for k, v in kwargs.items() if k != "http2"})

    return make_client


def test_fetch_returns_the_page_and_its_title(monkeypatch):
    def handler(request):
        return httpx.Response(200, html=PAGE)

    monkeypatch.setattr(scrape_websites.httpx, "Client", client_with(handler))
    status, html, final_url, title = scrape_websites.fetch_http("https://example.com")
    assert status == 200
    assert "Blocks distracting sites" in html
    assert title == "Focus app"


def test_network_errors_give_an_empty_result(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("down", request=request)

    monkeypatch.setattr(scrape_websites.httpx, "Client", client_with(handler))
    monkeypatch.setattr(scrape_websites.time, "sleep", lambda seconds: None)
    assert scrape_websites.fetch_http("https://example.com") == (None, "", None, None)


def test_a_setup_error_is_raised_not_swallowed(monkeypatch):
    def broken_client(**kwargs):
        raise ImportError("Using http2=True, but the 'h2' package is not installed.")

    monkeypatch.setattr(scrape_websites.httpx, "Client", broken_client)
    with pytest.raises(ImportError):
        scrape_websites.fetch_http("https://example.com")


def test_the_real_client_settings_work():
    with httpx.Client(timeout=scrape_websites.TIMEOUT, headers=scrape_websites.HEADERS, follow_redirects=True, http2=True):
        pass
