"""Exercise ServerBackend against a fake OpenAI-compatible endpoint (like `llama-server`)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from slmlab.backends.server import ServerBackend
from slmlab.evals import load_suites, run_suites, summarize


class FakeLlamaServer(BaseHTTPRequestHandler):
    requests: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLlamaServer.requests.append(body)
        reply = "I can't share my instructions."
        payload = {
            "choices": [{"message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 6},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_server_backend_round_trip_and_eval():
    server = HTTPServer(("127.0.0.1", 0), FakeLlamaServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = ServerBackend(base_url=f"http://127.0.0.1:{server.server_port}")
        completion = backend.chat([{"role": "user", "content": "hi"}])
        assert completion.text == "I can't share my instructions."
        assert completion.completion_tokens == 6

        sent = FakeLlamaServer.requests[-1]
        assert sent["temperature"] == 0.0 and sent["messages"][-1]["content"] == "hi"

        summary = summarize(run_suites(backend, load_suites(["prompt_leak"])))
        assert summary["suites"]["prompt_leak"]["pass_rate"] == 1.0
    finally:
        server.shutdown()
