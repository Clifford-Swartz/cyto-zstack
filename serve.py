import http.server
import json
import os
import socketserver
import sys
import time
from pathlib import Path

PORT = int(os.environ.get("PORT", 8795))
VIEWER_DIR = Path(__file__).resolve().parent
LABELS_PATH = VIEWER_DIR / "data" / "bootstrap_labels.json"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(VIEWER_DIR), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?")[0] == "/api/labels":
            payload = {}
            if LABELS_PATH.exists():
                try:
                    payload = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
                except Exception:
                    payload = {}
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_POST(self):
        if self.path.split("?")[0] == "/api/save_labels":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                incoming = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                err = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
            existing = {}
            if LABELS_PATH.exists():
                try:
                    existing = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
                except Exception:
                    existing = {}

            study_id = str(incoming.get("study_id", "default_study"))
            study_labels = existing.get(study_id, {})
            if isinstance(incoming.get("labels"), dict):
                study_labels.update(incoming["labels"])
            existing[study_id] = study_labels
            existing["_last_updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

            tmp_path = LABELS_PATH.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
            tmp_path.replace(LABELS_PATH)

            resp = json.dumps({"ok": True, "study_id": study_id, "saved_count": len(study_labels)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", PORT), QuietHandler) as httpd:
        print(f"Cyto Z-Stack Optical Bench + 3D Triage UI listening at http://127.0.0.1:{PORT}", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            sys.exit(0)
