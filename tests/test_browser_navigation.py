"""The browser driver waits for the main document before tests read its DOM."""

import itertools
import json
import os
import warnings
from collections import deque
from pathlib import Path

import pytest
from browser_cdp import Browser


class Socket:
    def __init__(self, messages):
        self.messages = deque(messages)

    def send(self, value):
        pass

    def recv(self, timeout):
        return json.dumps(self.messages.popleft())


def test_navigation_waits_for_its_own_main_document_not_an_old_page_or_subframe():
    browser = Browser.__new__(Browser)
    browser.ids = itertools.count(1)
    browser.events = []
    browser.socket = Socket(
        [
            {"id": 1, "result": {"frameId": "main", "loaderId": "next"}},
            {
                "method": "Page.lifecycleEvent",
                "params": {"frameId": "main", "loaderId": "old", "name": "DOMContentLoaded"},
            },
            {
                "method": "Page.lifecycleEvent",
                "params": {"frameId": "child", "loaderId": "next", "name": "DOMContentLoaded"},
            },
            {
                "method": "Page.lifecycleEvent",
                "params": {"frameId": "main", "loaderId": "next", "name": "DOMContentLoaded"},
            },
        ]
    )
    result = browser.call("Page.navigate", url="http://localhost/example")
    assert result == {"frameId": "main", "loaderId": "next"}
    assert not browser.socket.messages
    assert browser.events[-1]["params"]["loaderId"] == "next"


@pytest.mark.godot
def test_real_browser_connection_closes_without_deprecated_api_warnings():
    chrome = os.environ.get("CHROME")
    if not chrome:
        pytest.skip("CHROME is required for the browser lifecycle check")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        browser = Browser(chrome)
        profile = Path(browser.profile.name)
        try:
            assert browser.eval("6 * 7") == 42
        finally:
            browser.close()
    assert browser.process.poll() is not None
    assert not profile.exists()
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


@pytest.mark.godot
def test_failed_browser_domain_setup_closes_its_connection_process_and_profile(monkeypatch):
    chrome = os.environ.get("CHROME")
    if not chrome:
        pytest.skip("CHROME is required for the browser lifecycle check")
    created = []
    original_call = Browser.call

    def fail_domain(browser, method, **params):
        if method == "Log.enable":
            created.append(browser)
            raise RuntimeError("Injected domain setup failure")
        return original_call(browser, method, **params)

    monkeypatch.setattr(Browser, "call", fail_domain)
    with pytest.raises(RuntimeError, match="Injected domain setup failure"):
        Browser(chrome)
    assert len(created) == 1
    assert created[0].process.poll() is not None
    assert not Path(created[0].profile.name).exists()
