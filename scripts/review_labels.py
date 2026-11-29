"""Local web page for checking and correcting the proposed BDD100K test labels.

    python scripts/review_labels.py --bdd D:/datasets/bdd_val

Opens http://127.0.0.1:8010. Every change is saved to ``review.json`` at once,
so the page can be closed and reopened. The server listens on this computer
only.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

PAGE = Path(__file__).with_name("review_page.html")
ANSWERS = {"yes", "no", "unsure", None}
LABELS = {"cone", "barrier", "unsure"}


def apply_change(review: dict, change: dict) -> None:
    """Validate one edit from the page and apply it to ``review``."""
    if change.get("kind") == "sign":
        item = next((s for s in review["signs"] if s["key"] == change.get("key")), None)
        if item is None or change.get("answer") not in ANSWERS:
            raise ValueError("unknown sign or answer")
        item["answer"] = change["answer"]
        return
    if change.get("kind") == "frame":
        item = next((f for f in review["frames"] if f["image"] == change.get("image")), None)
        if item is None:
            raise ValueError("unknown frame")
        boxes = []
        for box in change.get("boxes", []):
            values = [float(v) for v in box["box"]]
            if box["label"] not in LABELS or len(values) != 4:
                raise ValueError("bad box")
            if values[2] <= values[0] or values[3] <= values[1]:
                raise ValueError("empty box")
            boxes.append({"label": box["label"], "box": values})
        item["boxes"], item["done"] = boxes, bool(change.get("done"))
        return
    raise ValueError("unknown change")


def make_handler(bdd: Path, review: dict, port: int):
    store = bdd / "review.json"
    lock = threading.Lock()
    images = {s["image"] for s in review["signs"]} | {f["image"] for f in review["frames"]}
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, body: bytes, kind: str = "text/plain") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def allowed(self) -> bool:
            # Rejects requests that reach the server under another host name.
            if self.headers.get("Host") in hosts:
                return True
            self.reply(HTTPStatus.FORBIDDEN, b"forbidden")
            return False

        def do_GET(self) -> None:
            if not self.allowed():
                return
            path = urlparse(self.path).path
            if path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/data":
                with lock:
                    self.reply(200, json.dumps(review).encode(), "application/json")
            elif path.startswith("/image/") and path[7:] in images:
                self.reply(200, (bdd / "images" / "bdd" / f"{path[7:]}.jpg").read_bytes(),
                           "image/jpeg")
            else:
                self.reply(HTTPStatus.NOT_FOUND, b"not found")

        def do_POST(self) -> None:
            if not self.allowed():
                return
            if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
                self.reply(HTTPStatus.BAD_REQUEST, b"bad request")
                return
            try:
                change = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    apply_change(review, change)
                    partial = store.with_suffix(".part")
                    partial.write_text(json.dumps(review), encoding="utf-8")
                    os.replace(partial, store)
            except (ValueError, KeyError, TypeError) as error:
                self.reply(HTTPStatus.BAD_REQUEST, str(error).encode())
                return
            self.reply(200, b"saved")

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bdd", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    review = json.loads((args.bdd / "review.json").read_text(encoding="utf-8"))
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 make_handler(args.bdd, review, args.port))
    address = f"http://127.0.0.1:{args.port}"
    print(f"label review at {address} (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
