import json
import unittest
from unittest.mock import patch

from scripts.web_response_poller import wait_for_request


class FakeResponse:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.value).encode("utf-8")


class WebResponsePollerTests(unittest.TestCase):
    def test_waits_then_claims_request_and_returns_saved_settings(self):
        settings = "questions:\n  - key: sample\n"
        responses = iter(
            [
                {"state": "idle"},
                {"state": "requested", "question_settings": settings},
                {"started": True},
            ]
        )
        requests = []

        def fake_urlopen(request, timeout):
            requests.append((request.full_url, request.get_method(), timeout))
            return FakeResponse(next(responses))

        with patch("scripts.web_response_poller.urllib.request.urlopen", fake_urlopen):
            with patch("scripts.web_response_poller.time.sleep") as sleep:
                result = wait_for_request(
                    "http://localhost:9178",
                    "secret",
                    server_is_alive=lambda: True,
                )

        self.assertEqual(result, settings)
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[0][1], "GET")
        self.assertEqual(requests[1][1], "GET")
        self.assertEqual(requests[2][1], "POST")
        self.assertTrue(requests[2][0].endswith("/api/run/start"))
        sleep.assert_called_once_with(5)

    def test_fails_if_web_server_stops(self):
        with self.assertRaisesRegex(RuntimeError, "web service exited"):
            wait_for_request(
                "http://localhost:9178",
                "secret",
                server_is_alive=lambda: False,
            )

    def test_rejects_request_without_question_settings(self):
        with patch(
            "scripts.web_response_poller.urllib.request.urlopen",
            lambda *_args, **_kwargs: FakeResponse({"state": "requested"}),
        ):
            with self.assertRaisesRegex(RuntimeError, "缺少问题/权重配置"):
                wait_for_request("http://localhost:9178", "secret")


if __name__ == "__main__":
    unittest.main()
