"""Adds a 'Cover score (.abc)' picker to Flash LoRA Studio's Generate page.

Run from the Studio folder:   .venv\\Scripts\\python.exe add_cover_ui.py
Makes studio\\server.py.bak and studio\\app.js.bak first. Safe to run twice (it skips what is already patched).
"""
from pathlib import Path
import shutil, sys

ROOT = Path(__file__).resolve().parent
SERVER, APP = ROOT / "studio" / "server.py", ROOT / "studio" / "app.js"

def load(p):
    raw = p.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    return raw.replace("\r\n", "\n"), crlf

def save(p, text, crlf):
    p.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))

def once(text, old, new, what):
    if text.count(old) != 1:
        sys.exit(f"STOP: expected exactly one place for '{what}' but found {text.count(old)}. Nothing was changed. "
                 "Send me this message.")
    return text.replace(old, new)

# ---------------------------------------------------------------- server.py
s, crlf_s = load(SERVER)
if "cover-scores" in s:
    print("server.py already patched, skipping")
else:
    shutil.copy2(SERVER, SERVER.with_suffix(".py.bak"))
    s = once(s,
"    bpm:int|None=Field(default=None,ge=1,le=300)\n@app.post('/render')",
"""    bpm:int|None=Field(default=None,ge=1,le=300)
    score_file:str=Field(default='',max_length=300)

def _cover_scores():
    import json as _json
    base=R/'studio'/'library'
    names={}
    for t in base.glob('*/tracks.json'):
        try:
            for row in _json.loads(t.read_text('utf-8')):
                names[Path(row['path']).stem]=row.get('name','')
        except Exception:pass
    found=[]
    for p in sorted(base.rglob('*.abc')):
        found.append(dict(file=p.relative_to(R).as_posix(),label=p.parent.name+' / '+(names.get(p.stem) or p.stem)))
    return found

@app.get('/cover-scores')
def cover_scores():
    return _cover_scores()

@app.post('/render')""", "Render model")
    s = once(s,
"            check(d.caption.strip() and d.lyrics.strip(),'Enter a description and lyrics.')",
"""            check(d.caption.strip() and d.lyrics.strip(),'Enter a description and lyrics.')
            check(not d.score_file or d.score_file in [x['file'] for x in _cover_scores()],'Unknown cover score')""",
"render checks")
    save(SERVER, s, crlf_s)
    print("server.py patched")

# ---------------------------------------------------------------- app.js
a, crlf_a = load(APP)
if "coverScore" in a:
    print("app.js already patched, skipping")
else:
    shutil.copy2(APP, APP.with_suffix(".js.bak"))
    a = a.rstrip("\n") + """

/* Cover score picker: adds a "Cover score (.abc)" menu to the Generate form */
;(()=>{
 let busy=false
 async function addCoverPicker(){
  const f=document.getElementById('render')
  if(busy||!f||f.elements.score_file)return
  busy=true
  try{
   let list=[]
   try{list=await (await fetch('/cover-scores')).json()}catch(e){return}
   const form=document.getElementById('render')
   const host=form&&form.querySelector('.arrange')
   if(!host||form.elements.score_file)return
   const wrap=document.createElement('div')
   wrap.className='coverScore'
   wrap.style.cssText='margin-top:14px;display:grid;gap:6px'
   const label=document.createElement('label')
   label.textContent='Cover score (.abc)'
   const sel=document.createElement('select')
   sel.name='score_file'
   sel.add(new Option('None (normal song)',''))
   for(const s of list)sel.add(new Option(s.label,s.file))
   label.appendChild(document.createElement('br'))
   label.appendChild(sel)
   const note=document.createElement('p')
   note.className='muted'
   note.textContent=list.length
    ?'Optional. Flash follows this song\\u2019s melody and chords instead of writing its own score. Set Duration to about the original\\u2019s length.'
    :'No scores found yet. Write scores for your songs first (Score extraction in Settings), then reload.'
   wrap.appendChild(label)
   wrap.appendChild(note)
   host.insertAdjacentElement('afterend',wrap)
  }finally{busy=false}
 }
 new MutationObserver(()=>{addCoverPicker()}).observe(document.body,{childList:true,subtree:true})
 addCoverPicker()
})()
"""
    save(APP, a, crlf_a)
    print("app.js patched")

print("Done. Restart Studio (close its console window and run Flash_Studio.bat again).")