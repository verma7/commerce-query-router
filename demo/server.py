"""Tiny demo server: type a query, see the routing decision live.

Run:  .venv/bin/python demo/server.py   then open http://localhost:8642
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from predict import Router  # noqa: E402

router = Router()
INDEX = (Path(__file__).parent / "index.html").read_bytes()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/classify":
            q = parse_qs(u.query).get("q", [""])[0].strip()
            body = json.dumps(router.predict(q) if q else {"error": "empty query"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
        else:
            body = INDEX
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("demo on http://localhost:8642")
    HTTPServer(("127.0.0.1", 8642), Handler).serve_forever()
