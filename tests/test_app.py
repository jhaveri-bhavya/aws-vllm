"""Runs the chat page against a fake vLLM server. No model, Docker or AWS needed."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "ui" / "app.py")


class FakeVLLM(BaseHTTPRequestHandler):
    requests = []
    fail = False

    def log_message(self, *args):
        pass

    def reply(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200, "application/json", json.dumps(
            {"object": "list", "data": [{"id": "fake-model", "object": "model", "created": 0, "owned_by": "x"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.fail:
            return self.reply(400, "application/json", b'{"error": {"message": "context too long"}}')
        self.requests.append(body)
        chunks = [{"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "fake-model",
                   "choices": [{"index": 0, "delta": {"content": t}, "finish_reason": None}]} for t in ("Hel", "lo")]
        self.reply(200, "text/event-stream",
                   ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode())


class ChatTest(unittest.TestCase):
    def setUp(self):
        FakeVLLM.requests, FakeVLLM.fail = [], False
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        os.environ["VLLM_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
        self.app = AppTest.from_file(APP, default_timeout=30).run()

    def ask(self, text):
        self.app.chat_input[0].set_value(text).run()
        self.assertFalse(self.app.exception)

    def test_streams_answer_and_sends_history(self):
        self.ask("hi")
        self.ask("again")
        self.assertEqual([m["content"] for m in FakeVLLM.requests[1]["messages"]], ["hi", "Hello", "again"])

    def test_failed_question_is_not_kept(self):
        FakeVLLM.fail = True
        self.ask("hi")
        self.assertIn("context too long", self.app.error[0].value)
        self.assertEqual(self.app.session_state["messages"], [])

    def test_clear_chat(self):
        self.ask("hi")
        self.app.button[0].click().run()
        self.assertEqual(len(self.app.chat_message), 0)

    def test_server_down(self):
        os.environ["VLLM_URL"] = "http://127.0.0.1:1/v1"
        app = AppTest.from_file(APP, default_timeout=30).run()
        self.assertIn("not reachable", app.error[0].value)


if __name__ == "__main__":
    unittest.main()
