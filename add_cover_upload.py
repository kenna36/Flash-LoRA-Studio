"""Upgrades the Cover score picker in Flash LoRA Studio: adds an 'Upload reference song' button that
writes the score inside the app (SheetSage2) and selects it for you.

Run from the Studio folder (after add_cover_ui.py):   .venv\\Scripts\\python.exe add_cover_upload.py
Keeps your .bak backups. Safe to run twice.
"""
from pathlib import Path
import shutil, sys

ROOT = Path(__file__).resolve().parent
SERVER, APP = ROOT / "studio" / "server.py", ROOT / "studio" / "app.js"

def load(p):
    raw = p.read_bytes().decode("utf-8")
    return raw.replace("\r\n", "\n"), "\r\n" in raw

def save(p, text, crlf):
    p.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))

def backup(p, tag):
    b = p.with_name(p.name + tag)
    if not b.exists():
        shutil.copy2(p, b)

def once(text, old, new, what):
    if text.count(old) != 1:
        sys.exit(f"STOP: expected exactly one place for '{what}' but found {text.count(old)}. Nothing was changed. "
                 "Send me this message.")
    return text.replace(old, new)

SERVER_BLOCK = '''@app.get('/cover-scores')
def cover_scores():
    return _cover_scores()

from fastapi import Form as _Form
_cover_job=dict(state='idle',message='',file='',name='')

def _cover_worker(song,score_path):
    import os as _os,subprocess as _sp,sys as _sys,json as _j
    st=_cover_job
    try:
        env=dict(_os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1')
        (R/'logs').mkdir(exist_ok=True)
        log=open(R/'logs'/'cover-score.log','w',encoding='utf-8',errors='replace')
        p=_sp.Popen([_sys.executable,'-u','-m','backend.scores'],cwd=str(R/'trainer-v4'),env=env,text=True,encoding='utf-8',
                    stdin=_sp.PIPE,stdout=_sp.PIPE,stderr=log,creationflags=getattr(_sp,'CREATE_NO_WINDOW',0))
        p.stdin.write(_j.dumps([song])+'\\n')
        p.stdin.close()
        done=False
        for line in p.stdout:
            try:m=_j.loads(line)
            except ValueError:continue
            t=m.get('t')
            if t=='song':st.update(message='Listening to the song...')
            elif t=='written':
                done=True
                st.update(state='done',message='Score ready',file=score_path)
            elif t=='failed':st.update(state='error',message=str(m.get('error') or 'Failed'))
            elif t=='error':st.update(state='error',message=str(m.get('error') or 'Error'))
        p.wait()
        if not done and st['state']=='running':
            st.update(state='error',message='Score extraction stopped. See logs/cover-score.log')
    except Exception as e:
        st.update(state='error',message=str(e)[:300])

@app.post('/cover-upload')
def cover_upload(file:UploadFile,lyrics:str=_Form('')):
    check(components.ready()['scores'],'Install Score extraction in Settings first.')
    try:busy=bool(active())
    except Exception:busy=False
    check(not busy,'Wait for the current training or generation to finish, then try again.')
    import threading as _th
    with lock:
        check(_cover_job['state']!='running','A score is already being written')
        name=Path(file.filename or '').name
        ext=Path(name).suffix.lower()
        check(ext in ('.wav','.flac','.mp3','.ogg'),'Choose a wav, flac, mp3 or ogg file')
        check(shutil.disk_usage(R).free>(file.size or 0)+5*2**30,'Insufficient disk space')
        stem=''.join(c if c.isalnum() or c in ' _-' else '_' for c in Path(name).stem).strip()[:60] or 'reference'
        folder=R/'studio'/'library'/'Covers'
        folder.mkdir(parents=True,exist_ok=True)
        dest=folder/(stem+ext)
        if dest.exists() or dest.with_suffix('.abc').exists():dest=folder/(stem+'-'+uuid.uuid4().hex[:6]+ext)
        with dest.open('xb') as out:shutil.copyfileobj(file.file,out)
        try:info=sf.info(dest)
        except Exception:
            dest.unlink(missing_ok=True)
            check(False,'Could not read this audio file')
        if not(10<=info.duration<=600 and info.channels<=2):
            dest.unlink(missing_ok=True)
            check(False,'Expected 10-600 seconds, mono or stereo')
        song=dict(name=dest.stem,path=str(dest.resolve()),lyrics=(lyrics or '').strip()[:20000] or '[Instrumental]',bpm=None)
        score_path=dest.with_suffix('.abc').relative_to(R).as_posix()
        _cover_job.update(state='running',message='Starting SheetSage2 (the first load can take a minute)...',file='',name=dest.stem)
        _th.Thread(target=_cover_worker,args=(song,score_path),daemon=True).start()
        return dict(ok=True)

@app.get('/cover-job')
def cover_job():
    return _cover_job
'''

JS_MARK = "/* Cover score picker v2"
JS_BLOCK = """
/* Cover score picker v2: pick a score, or upload a reference song to make one */
;(()=>{
 let busy=false,timer=null
 const text=(id,msg)=>{const e=document.getElementById(id);if(e)e.textContent=msg}
 const fill=(sel,list,keep)=>{
  sel.textContent=''
  sel.add(new Option('None (normal song)',''))
  for(const s of list)sel.add(new Option(s.label,s.file))
  if(keep&&list.some(s=>s.file===keep))sel.value=keep
 }
 const scores=async()=>{try{return await (await fetch('/cover-scores')).json()}catch(e){return []}}
 function watch(){
  clearInterval(timer)
  timer=setInterval(async()=>{
   let j
   try{j=await (await fetch('/cover-job')).json()}catch(e){return}
   if(j.state==='running'){text('coverStatus',j.message||'Working...');return}
   clearInterval(timer)
   if(j.state==='done'){
    const sel=document.querySelector('#render [name=score_file]')
    if(sel)fill(sel,await scores(),j.file)
    text('coverStatus','Score ready and selected: '+(j.name||''))
   }else if(j.state==='error'){
    text('coverStatus',(j.message||'Failed')+' If it says the voice was not told apart, clear the lyrics box and upload again.')
   }
  },2000)
 }
 async function send(file){
  if(!file)return
  const fd=new FormData()
  fd.append('file',file)
  const ly=document.getElementById('coverLyrics')
  fd.append('lyrics',ly?ly.value:'')
  text('coverStatus','Uploading...')
  try{
   const r=await fetch('/cover-upload',{method:'POST',headers:{'X-Studio':'local'},body:fd})
   if(!r.ok){
    let m='Upload failed'
    try{const e=await r.json();m=typeof e.detail==='string'?e.detail:m}catch(_){}
    text('coverStatus',m)
    return
   }
  }catch(e){text('coverStatus','Upload failed');return}
  text('coverStatus','Starting SheetSage2 (the first load can take a minute)...')
  watch()
 }
 async function addCoverPicker(){
  const f=document.getElementById('render')
  if(busy||!f||f.elements.score_file)return
  busy=true
  try{
   const list=await scores()
   const form=document.getElementById('render')
   const host=form&&form.querySelector('.arrange')
   if(!host||form.elements.score_file)return
   const wrap=document.createElement('div')
   wrap.className='coverScore'
   wrap.style.cssText='margin-top:14px;display:grid;gap:8px'
   const label=document.createElement('label')
   label.textContent='Cover score (.abc)'
   const sel=document.createElement('select')
   sel.name='score_file'
   fill(sel,list,'')
   label.appendChild(document.createElement('br'))
   label.appendChild(sel)
   const pick=document.createElement('label')
   pick.className='btn'
   pick.textContent='Upload reference song'
   const input=document.createElement('input')
   input.type='file'
   input.hidden=true
   input.accept='.mp3,.flac,.wav,.ogg'
   input.addEventListener('change',()=>{send(input.files[0]);input.value=''})
   pick.appendChild(input)
   const det=document.createElement('details')
   const sum=document.createElement('summary')
   sum.textContent='Reference lyrics (optional)'
   const ta=document.createElement('textarea')
   ta.id='coverLyrics'
   ta.rows=4
   ta.placeholder='Paste the song\\u2019s lyrics if it has a sung melody to follow. Leave empty to follow chords and instruments only.'
   det.appendChild(sum)
   det.appendChild(ta)
   const note=document.createElement('p')
   note.className='muted'
   note.id='coverStatus'
   note.textContent='Optional. Flash follows this song\\u2019s melody and chords instead of writing its own score. Upload a song to make one (needs the GPU free), then set Duration close to its length.'
   wrap.append(label,pick,det,note)
   host.insertAdjacentElement('afterend',wrap)
  }finally{busy=false}
 }
 new MutationObserver(()=>{addCoverPicker()}).observe(document.body,{childList:true,subtree:true})
 addCoverPicker()
})()
"""

# ---------------------------------------------------------------- server.py
s, crlf_s = load(SERVER)
if "cover-upload" in s:
    print("server.py already upgraded, skipping")
else:
    if "cover-scores" not in s:
        sys.exit("STOP: run add_cover_ui.py first.")
    backup(SERVER, ".bak2")
    s = once(s, "@app.get('/cover-scores')\ndef cover_scores():\n    return _cover_scores()\n", SERVER_BLOCK, "cover-scores route")
    save(SERVER, s, crlf_s)
    print("server.py upgraded")

# ---------------------------------------------------------------- app.js
a, crlf_a = load(APP)
if JS_MARK in a:
    print("app.js already upgraded, skipping")
else:
    backup(APP, ".bak2")
    cut = a.find("\n\n/* Cover score picker:")
    if cut != -1:
        a = a[:cut]
    a = a.rstrip("\n") + "\n" + JS_BLOCK
    save(APP, a, crlf_a)
    print("app.js upgraded")

print("Done. Restart Studio (close its console window and run Flash_Studio.bat again), then press Ctrl+F5 on the page.")