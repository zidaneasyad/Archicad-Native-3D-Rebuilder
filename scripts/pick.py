"""A person picks the right reading of a part from the question sheets (n3dr/engine/ask.py). Local page, nothing leaves this computer.

  python scripts/pick.py out/ask [--only id,id,...] [--port 8766] [--no-open]

Each click is saved at once in answers/<object>.json, the known answers scripts/calibrate.py scores the engine against.
The page never says what the engine or an AI chose. "None of these" keeps the person's own words and is no tool answer.
"""
import argparse
import json
import re
import sys
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSWERS = ROOT / "answers"

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Pick the right element</title>
<style>
:root{--bg:#f4f4f2;--card:#fff;--ink:#222;--dim:#666;--line:#d5d5d0;--hot:#b8432c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 "Segoe UI",system-ui,sans-serif}
main{max-width:1500px;margin:0 auto;padding:20px}header{display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
h1{font-size:20px;margin:0}#n{color:var(--dim)}.sheet{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px;margin:14px 0}
.sheet img{display:block;width:100%;height:auto}.row{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}
button{font:inherit;min-height:44px;padding:8px 16px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);cursor:pointer}
button:hover{border-color:var(--ink)}button:focus-visible,input:focus-visible{outline:3px solid #4a7fb5;outline-offset:1px}
button[aria-pressed=true]{background:var(--hot);border-color:var(--hot);color:#fff}
label{display:block;margin-top:12px}input{font:inherit;width:100%;min-height:44px;padding:8px 10px;border:1px solid var(--line);border-radius:6px}
#msg{min-height:1.5em;color:var(--dim)}</style>
<main><header><h1>How would you build the red part in Archicad?</h1><span id=n></span></header>
<div class=sheet><img id=im alt=""></div>
<div class=row id=opts></div>
<label for=note>Your own way or a remark (saved while you type, no button needed)</label><input id=note>
<div id=msg role=status></div>
<div class=row><button id=back>Back</button><button id=next>Next</button></div></main>
<script>
let Q=[],i=0;const $=s=>document.getElementById(s);
let timer=0;
async function send(q,pick,note){clearTimeout(timer);
 const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:q.id,pick,note})}).catch(()=>null);
 if(!r||!r.ok){$('msg').textContent='NOT saved: is the pick script still running?';return false}
 q.pick=pick;q.note=note;return true}
async function keep(){const q=Q[i],note=$('note').value.trim();                    // a note alone is an answer too
 if(note===(q.note||''))return true;const ok=await send(q,q.pick||'NOTE',note);if(ok&&Q[i]===q){$('msg').textContent='Note saved.';count()}return ok}
async function save(pick){const q=Q[i],note=$('note').value.trim();
 if(pick==='NONE'&&!note){$('msg').textContent='Say in a few words how you would build it, then click again.';$('note').focus();return}
 if(!await send(q,pick,note))return;if(i<Q.length-1)i++;show()}
async function go(d){if(await keep()){i+=d;show()}}
function count(){$('n').textContent=(i+1)+' of '+Q.length+' · '+Q.filter(x=>x.pick).length+' answered'}
function show(){const q=Q[i],done=Q.filter(x=>x.pick).length;$('im').src='/sheet/'+q.id+'.png';$('im').alt='Part '+q.id+' and its options';
 count();$('note').value=q.note||'';
 $('msg').textContent=done===Q.length?'All answered and saved. You can still change any of them.':q.pick?'Saved.':'';
 $('opts').replaceChildren(...[...q.options.map(o=>[o.letter,o.letter+': '+o.tools]),['NONE','None of these'],['UNSURE','No opinion']].map(([l,t])=>{
  const b=document.createElement('button');b.textContent=t;b.setAttribute('aria-pressed',q.pick===l);b.onclick=()=>save(l);return b}));
 $('back').disabled=!i;$('next').disabled=i===Q.length-1}
$('back').onclick=()=>go(-1);$('next').onclick=()=>go(1);$('note').oninput=()=>{clearTimeout(timer);timer=setTimeout(keep,500)};$('note').onchange=keep;
fetch('/questions').then(r=>r.json()).then(q=>{Q=q;i=Math.max(0,Q.findIndex(x=>!x.pick));show()});
</script>"""


def tools_of(text):
    """'2 x Beam + 1 x Column' -> ['BEAM', 'COLUMN']"""
    return sorted({t.split(" x ")[1].upper() for t in text.split(" + ")})


def load(name):
    p = ANSWERS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"object": name, "by": "picked from sheets", "parts": {}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--only")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    d = Path(a.folder).resolve()
    qs = {q["id"]: q for f in sorted(d.glob("*.questions.json")) for q in json.loads(f.read_text(encoding="utf-8"))}
    ids = a.only.split(",") if a.only else list(qs)
    if missing := [i for i in ids if i not in qs]:
        sys.exit(f"no such question: {missing}")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def out(self, body, kind="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self.out(PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/questions":
                got = {}
                for n in {qs[i]["object"] for i in ids}:
                    got.update({f"{n}-{k}": v for k, v in load(n).get("picks", {}).items()})
                for i, v in got.items():                     # a redrawn sheet has other letters: found again by its tools
                    if v.get("tools") and i in qs:
                        v["pick"] = next((o["letter"] for o in qs[i]["options"] if o["tools"] == v["tools"]), "NOTE")
                keep = ("pick", "note")
                return self.out(json.dumps([{**qs[i], **{k: got[i][k] for k in keep if i in got}} for i in ids]).encode())
            m = re.fullmatch(r"/sheet/([\w-]+)\.png", self.path)
            if m and m[1] in qs:
                return self.out((d / f"{m[1]}.png").read_bytes(), "image/png")
            self.out(b"{}", code=404)

        def do_POST(self):
            host = self.headers.get("Origin", "")            # only this page may write
            if self.path != "/save" or host not in (f"http://localhost:{a.port}", f"http://127.0.0.1:{a.port}"):
                return self.out(b"{}", code=403)
            x = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 20000)))
            q = qs.get(x.get("id"))
            opt = next((o for o in q["options"] if o["letter"] == x.get("pick")), None) if q else None
            if not q or not (opt or x.get("pick") in ("NONE", "UNSURE", "NOTE")):
                return self.out(b"{}", code=400)
            k, ans = q["id"][len(q["object"]) + 1:], load(q["object"])
            ans.setdefault("picks", {})[k] = {"pick": x["pick"], "tools": opt["tools"] if opt else None, "note": str(x.get("note", ""))[:2000]}
            if x["pick"] != "NOTE":                          # tools read from a note stay when only the note changes
                ans["parts"].pop(k, None)
            if opt:
                ans["parts"][k] = tools_of(opt["tools"])
            ANSWERS.mkdir(exist_ok=True)
            (ANSWERS / f"{q['object']}.json").write_text(json.dumps(ans, indent=1), encoding="utf-8")
            self.out(b"{}")

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"{len(ids)} questions ({dict(Counter(qs[i]['object'] for i in ids))}) on http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
    if not a.no_open:
        webbrowser.open(f"http://localhost:{a.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
