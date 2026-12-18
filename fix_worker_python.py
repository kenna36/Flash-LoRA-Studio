"""Fix: run the cover-score worker with Studio's .venv Python (which has torch), and show a clearer error hint.
Run from the Studio folder:   .venv\\Scripts\\python.exe fix_worker_python.py
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SERVER, APP = ROOT / "studio" / "server.py", ROOT / "studio" / "app.js"

def load(p):
    raw = p.read_bytes().decode("utf-8")
    return raw.replace("\r\n", "\n"), "\r\n" in raw

def save(p, text, crlf):
    p.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))

s, c = load(SERVER)
old = "[_sys.executable,'-u','-m','backend.scores']"
new = "[(str(R/'.venv'/'Scripts'/'python.exe') if (R/'.venv'/'Scripts'/'python.exe').is_file() else _sys.executable),'-u','-m','backend.scores']"
if new in s:
    print("server.py already fixed")
elif s.count(old) == 1:
    save(SERVER, s.replace(old, new), c)
    print("server.py fixed")
else:
    sys.exit(f"STOP: expected one worker line in server.py, found {s.count(old)}. Send me this message.")

a, c = load(APP)
old = "text('coverStatus',(j.message||'Failed')+' If it says the voice was not told apart, clear the lyrics box and upload again.')"
new = "text('coverStatus',(j.message||'Failed')+(/voice/i.test(j.message||'')?' Clear the lyrics box and upload again.':''))"
if new in a:
    print("app.js already fixed")
elif a.count(old) == 1:
    save(APP, a.replace(old, new), c)
    print("app.js fixed")
else:
    print("app.js hint left as it was (not found), that part is optional")

print("Done. Close Studio and its console window, start it again, press Ctrl+F5 on the page.")