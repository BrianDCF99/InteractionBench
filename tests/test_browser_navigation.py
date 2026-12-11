"""The browser driver waits for the main document before tests read its DOM."""

import itertools
import json
from collections import deque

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
