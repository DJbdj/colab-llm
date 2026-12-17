import json
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn

from scripts.decision_web import create_app


QUESTIONS = """questions:
  - key: sample
    type: noul
    instructions: Does the video contain a visible sample feature?
    weight: 1
"""
API_KEY = "test-api-key"


class DecisionWebRunLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.questions_path = root / "questions.yaml"
        self.questions_path.write_text(QUESTIONS, encoding="utf-8")
        self.persistent_path = root / "drive-questions.yaml"
        app = create_app(self.questions_path, self.persistent_path, API_KEY)

        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(128)
        self.base_url = f"http://127.0.0.1:{self.listener.getsockname()[1]}"
        self.server = uvicorn.Server(uvicorn.Config(app, log_level="critical"))
        self.thread = threading.Thread(
            target=self.server.run,
            kwargs={"sockets": [self.listener]},
            daemon=True,
        )
        self.thread.start()
        for _ in range(100):
            try:
                self.request("/health")
                break
            except (OSError, urllib.error.URLError):
                time.sleep(0.05)
        else:
            self.fail("web service did not start")

    def tearDown(self):
        self.server.should_exit = True
        self.thread.join(timeout=5)
        self.listener.close()
        self.temp_dir.cleanup()

    def request(self, path, method="GET", body=None, content_type="application/yaml"):
        headers = {"Authorization": f"Bearer {API_KEY}"}
        if body is not None:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(
            self.base_url + path,
            data=body,
            headers=headers,
            method=method,
        )
        try:
            response = urllib.request.urlopen(req, timeout=2)
        except urllib.error.HTTPError as error:
            response = error
        return response.code, json.loads(response.read().decode("utf-8"))

    def test_request_is_queued_then_completed_by_notebook(self):
        self.assertEqual(self.request("/api/questions", "PUT", QUESTIONS.encode())[0], 200)

        status, response = self.request("/api/run", "POST", QUESTIONS.encode())
        self.assertEqual(status, 200)
        self.assertTrue(response["started"])
        status, response = self.request("/api/status")
        self.assertEqual(status, 200)
        self.assertEqual(response["state"], "requested")
        self.assertEqual(response["question_settings"], QUESTIONS)

        self.assertEqual(self.request("/api/run", "POST", QUESTIONS.encode())[0], 409)
        self.assertEqual(self.request("/api/run/start", "POST")[0], 200)
        self.assertEqual(self.request("/api/status")[1]["state"], "running")

        status, response = self.request(
            "/api/run/finish",
            "POST",
            json.dumps({"state": "done", "results_dir": "/results/run-1"}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertTrue(response["finished"])
        self.assertEqual(self.request("/api/status")[1]["state"], "done")

    def test_visual_editor_can_parse_and_format_question_yaml(self):
        status, parsed = self.request("/api/questions/parse", "POST", QUESTIONS.encode())
        self.assertEqual(status, 200)
        self.assertEqual(parsed["document"]["questions"][0]["key"], "sample")

        status, formatted = self.request(
            "/api/questions/format",
            "POST",
            json.dumps(parsed["document"], ensure_ascii=False).encode(),
            "application/json",
        )
        self.assertEqual(status, 200)
        self.assertIn("key: sample", formatted["yaml"])
        self.assertEqual(
            self.request("/api/questions/parse", "POST", formatted["yaml"].encode())[1]["document"],
            parsed["document"],
        )

    def test_visual_editor_rejects_invalid_yaml(self):
        status, response = self.request(
            "/api/questions/parse",
            "POST",
            b"questions: []",
        )
        self.assertEqual(status, 422)
        self.assertIn("非空 questions", response["detail"])

    def test_custom_type_can_be_saved_but_not_started(self):
        custom = """questions:
  - key: sample
    type: custom_kind
    instructions: Does the video contain a visible sample feature?
    weight: 1
    criteria:
      labels:
        - yes
        - no
"""
        status, _ = self.request("/api/questions/parse", "POST", custom.encode())
        self.assertEqual(status, 200)
        self.assertEqual(self.request("/api/questions", "PUT", custom.encode())[0], 200)

        status, response = self.request("/api/run", "POST", custom.encode())
        self.assertEqual(status, 422)
        self.assertIn("不支持 type 'custom_kind'", response["detail"])

    def test_bool_type_is_accepted_for_evaluation(self):
        boolean = QUESTIONS.replace("type: noul", "type: bool")
        self.assertEqual(self.request("/api/questions", "PUT", boolean.encode())[0], 200)
        status, response = self.request("/api/run", "POST", boolean.encode())
        self.assertEqual(status, 200)
        self.assertTrue(response["started"])


if __name__ == "__main__":
    unittest.main()
