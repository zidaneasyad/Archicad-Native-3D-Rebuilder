"""3D preview of what the engine will build, where a person marks what they mean before anything goes to Archicad.

Usage:  python scripts/preview.py fixtures/<name>.json [<PREFIX>] [--port 8765] [--select <part>]
        opens a local page: the object shows at once, the readings appear when the engine is done (kept for next time).
        Marks are saved to intent/<name>.json; scripts/engine.py obeys them in every later run and live build.
        python scripts/preview.py fixtures/<name>.json --export <folder> [--select <part>]
        writes the same page as index.html + scene.json, to publish or send. Its marks come back with
        python scripts/preview.py fixtures/<name>.json --import <marks.json>
Nothing here talks to Archicad.
"""
import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.engine import intent as intents  # noqa: E402
from n3dr.engine.run import load, plan, read  # noqa: E402
from n3dr.preview import boxes, scene  # noqa: E402

PAGE = ROOT / "n3dr" / "preview.html"


def compact(o) -> bytes:
    """One part per line: readable diffs, small file."""
    parts = ",\n".join(json.dumps(p, separators=(",", ":")) for p in o["parts"])
    head = json.dumps({k: v for k, v in o.items() if k != "parts"}, separators=(",", ":"))
    return (head[:-1] + ',"parts":[\n' + parts + "\n]}").encode("utf-8")


def full_scene(src, prefix, select, jobs, raw=None, progress=None, log=print):
    raw = raw or load(src)
    r = read(src, log, jobs=jobs, data=raw, progress=progress)
    pl = plan(r, prefix, log=lambda *a: None)
    ids = {}
    for k in range(len(pl["parts"])):                # a part built from several elements: the ID they share
        if pl["parts"][k].tool not in ("SKIP", "OBJECT"):
            ids.setdefault(pl["old_of"](k), pl["writer"]._id(k))
    return r, {**scene(r, src.stem, raw, ids), "select": select}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture")
    ap.add_argument("prefix", nargs="?", default="PREVIEW")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--select", type=int, help="part shown first")
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--export", help="write the page and its data to this folder and stop")
    ap.add_argument("--import", dest="marks", help="take over marks saved from an exported page and stop")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    a = ap.parse_args()
    src = Path(a.fixture)

    if a.marks:
        marks = json.loads(Path(a.marks).read_text(encoding="utf-8"))
        marks = marks.get("data", marks)                 # as the artifact's database hands it out, or the marks alone
        if marks.get("object") != src.stem:
            raise SystemExit(f"these marks are for {marks.get('object')!r}, not {src.stem!r}")
        r = read(src, jobs=a.jobs)
        _, notes = intents.apply_all(r, marks)
        for n in notes:
            print(f"  #{n['part']}: {n['what']}" + ("" if n["ok"] else "  ** NOT APPLIED **"))
        intents.save(src, marks)
        print("->", intents.path_of(src))
        return
    if a.export:
        _, o = full_scene(src, a.prefix, a.select, a.jobs)
        out = Path(a.export)
        out.mkdir(parents=True, exist_ok=True)
        (out / "index.html").write_bytes(PAGE.read_bytes())
        (out / "scene.json").write_bytes(compact({**o, "intent": intents.load(src)}))
        print("->", out)
        return

    raw = load(src)
    st = {"scene": compact({**boxes(raw, src.stem), "select": a.select}), "r": None, "done": [], "ready": False, "error": None}

    def work():
        try:
            tell = lambda d, i: st["done"].append([d["part"], d["action"]])
            st["r"], o = full_scene(src, a.prefix, a.select, a.jobs, raw, tell)
            st["scene"], st["ready"] = compact(o), True
            print("ready")
        except Exception as e:
            st["error"] = repr(e)
            raise
    threading.Thread(target=work, daemon=True).start()
    host = f"127.0.0.1:{a.port}"
    hosts = {host, f"localhost:{a.port}"}

    class H(BaseHTTPRequestHandler):
        def send(self, body, kind="application/json", code=200):
            body = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def ours(self):                              # only this page, on this machine
            h = self.headers.get("Host")
            ok = h in hosts and self.headers.get("Origin") in (None, f"http://{h}")
            if not ok:
                self.send({"error": "not allowed"}, code=403)
            return ok

        def do_GET(self):
            if not self.ours():
                return
            path = self.path.split("?")[0]
            if path == "/":
                self.send(PAGE.read_bytes(), "text/html")
            elif path == "/scene.json":
                self.send(st["scene"])
            elif path == "/intent":
                self.send(intents.load(src))
            elif path == "/progress":
                self.send({"done": st["done"], "ready": st["ready"], "error": st["error"]})
            else:
                self.send({"error": "not found"}, code=404)

        def do_PUT(self):
            if not self.ours():
                return
            if self.path != "/intent":
                return self.send({"error": "not found"}, code=404)
            it = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if it.get("object") != src.stem or not isinstance(it.get("parts"), dict):
                return self.send({"error": "not an intent for this object"}, code=400)
            intents.save(src, it)
            notes = intents.apply_all(st["r"], it)[1] if st["r"] else []
            self.send({"saved": str(intents.path_of(src).relative_to(ROOT)), "notes": notes})

        def log_message(self, *x):
            pass

    print(f"preview: http://{host}/   (Ctrl+C stops it)")
    if not a.no_open:
        webbrowser.open(f"http://{host}/")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
