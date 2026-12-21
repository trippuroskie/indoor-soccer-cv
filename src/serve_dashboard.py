"""Lightweight Range-capable HTTP server for the live indoor soccer CV analytics dashboard."""

from __future__ import annotations

import argparse
import http.server
import mimetypes
import os
import re
import socketserver
from pathlib import Path


class RangeRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Serves static files with HTTP 206 Range support for smooth HTML5 video seeking."""

    def __init__(self, *args, directory: str | None = None, **kwargs):
        super().__init__(*args, directory=directory, **kwargs)

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] in ("/", ""):
            self.send_response(302)
            self.send_header("Location", "/web/" + self.path[1:])
            self.end_headers()
            return

        range_header = self.headers.get("Range")
        if not range_header:
            return super().do_GET()

        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404, "File not found")
            return

        file_size = os.path.getsize(path)
        m = re.match(r"bytes=(\d+)-(\d*)", range_header)
        if not m:
            return super().do_GET()

        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else file_size - 1
        end = min(end, file_size - 1)
        if start > end or start >= file_size:
            self.send_error(416, "Requested Range Not Satisfiable")
            return

        length = end - start + 1
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"

        self.send_response(206)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()

        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except BrokenPipeError:
                    break
                remaining -= len(chunk)

    def log_message(self, format: str, *args) -> None:
        pass  # Keep console clean


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve live indoor soccer CV dashboard")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", default=".", help="Project root directory")
    args = parser.parse_args()

    root = str(Path(args.root).resolve())

    def handler(*h_args, **h_kwargs):
        return RangeRequestHandler(*h_args, directory=root, **h_kwargs)

    class ReusableTCPServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

    with ReusableTCPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"Serving Indoor 6v6 CV Dashboard at http://127.0.0.1:{args.port}/", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
