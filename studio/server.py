from pathlib import Path
import training_text as textfit
from typing import Literal
import json,sys,os,re,hashlib,time,threading,subprocess,shutil,uuid,psutil
from fastapi import FastAPI,HTTPException,UploadFile
from fastapi.responses import FileResponse,JSONResponse
from pydantic import BaseModel,Field
import soundfile as sf
R=Path(__file__).resolve().parents[1]
os.chdir(R)
sys.path.insert(0,str(R/'trainer-v4'))
from backend import captioner,paths
import components,render_progress
app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
lock=threading.RLock()
D=R/'studio/library'
J=R/'projects'
D.mkdir(exist_ok=True)
J.mkdir(exist_ok=True)
port=7867
def check(ok,msg):
    if not ok: raise HTTPException(400,msg)
def read(p):return json.loads(p.read_text('utf8'))
def save(p,data):
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf8')
    q.replace(p)
def name(s):
    check(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 _-]{0,55}',s) and s==s.strip() and not Path(s).is_reserved(),'Use letters, numbers, spaces, - or _')
    return s
def library(n):return D/name(n)/'tracks.json'
J.mkdir(exist_ok=True)
(R/'logs').mkdir(exist_ok=True)
if not any(D.glob('*/tracks.json')):
    library('My songs').parent.mkdir(exist_ok=True)
    save(library('My songs'),[])
def jobs():return [p.parent.name for p in sorted(J.glob('*/songs.json'),key=lambda p:-p.stat().st_mtime)]
def folder(n):
    check(n in jobs(),'Unknown run')
    return J/n
def files():
    paths=[*J.glob('*/output/*.safetensors'),*J.glob('*/checkpoints/*/*.safetensors'),*R.glob('output/samples/*/*/music.wav')]
    return {str(p.relative_to(R).as_posix()):p for p in sorted(paths,key=lambda p:-p.stat().st_mtime)}
def events(w):
    f=w/'logs/events.jsonl'
    a=[]
    if f.exists():
        for l in f.read_text('utf8',errors='replace').splitlines():
            try:a.append(json.loads(l))
            except ValueError:pass
    return a
def music(n,i):
    a=read(library(n))
    check(0<=i<len(a),'Unknown track')
    p=Path(a[i]['path']).resolve()
    check(p.is_relative_to(D),'Invalid audio path')
    return p
@app.middleware('http')
async def guard(req,call):
    host=req.headers.get('host')
    if host not in (f'127.0.0.1:{port}',f'localhost:{port}') or req.headers.get('origin','http://'+host)!='http://'+host or (req.method=='POST' and req.headers.get('x-studio')!='local'):
        return JSONResponse({'detail':'Local requests only'},403)
    res=await call(req)
    res.headers['X-Content-Type-Options']='nosniff'
    res.headers['Cache-Control']='no-store'
    res.headers['Content-Security-Policy']="default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
    return res
@app.get('/')
def home():return FileResponse('studio/index.html')
@app.get('/ui/{file}')
def asset(file:str):
    if file=='mark.svg':return FileResponse('studio/mark.svg',media_type='image/svg+xml')
    if file=='inter.woff2':return FileResponse('studio/inter.woff2',media_type='font/woff2')
    check(file in ('app.js','style.css','icons.js','training.js'),'Invalid asset')
    return FileResponse(R/'studio'/file,media_type='text/css' if file.endswith('css') else 'text/javascript')
class RenameSong(BaseModel):
    id:str
    song_title:str=Field(max_length=120)

@app.post('/song-title')
def rename_song(d:RenameSong):
    with lock:
        p=files().get(d.id)
        check(p and p.name=='music.wav' and p.with_name('settings.json').is_file(),'Unknown song')
        config=p.with_name('settings.json')
        data=read(config)
        data['song_title']=d.song_title.strip()
        save(config,data)
        return {'song_title':data['song_title']}

def audio_name(p,strength=0):
    config=p.with_name('settings.json')
    data=read(config) if config.is_file() else {}
    title=data.get('song_title') or data.get('label') or 'music'
    title=re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]','_',title)[:120].strip(' .') or 'music'
    if re.match(r'^(CON|PRN|AUX|NUL|COM\d|LPT\d)(\.|$)',title,re.I):title='_'+title
    return title+(' - Luni' if strength=='luni' else f' - Hissyfilter {strength:.1f}' if strength else '')

@app.get('/file')
def file(id:str):
    p=files().get(id)
    check(p,'File not found')
    return FileResponse(p,filename=p.name if p.suffix!='.wav' else None)
@app.get('/audio')
def audio(n:str,i:int):return FileResponse(music(n,i))
@app.get('/tracks')
def tracks(n:str):
    check(library(n).exists(),'Dataset missing')
    return read(library(n))
@app.post('/create')
def create(n:str,source:str=''):
    with lock:
        p=library(n)
        check(not p.parent.exists(),'Choose a new dataset name')
        rows=tracks(source) if source else []
        p.parent.mkdir()
        save(p,rows)
        if source and (library(source).parent/'timeline.json').is_file():
            shutil.copyfile(library(source).parent/'timeline.json',p.parent/'timeline.json')
class Edit(BaseModel):
    caption:str=Field(max_length=3500)
    lyrics:str=Field(max_length=60000)
    bpm:int|None=Field(default=None,ge=1,le=500)
    keyscale:str=''
    timesignature:str=''
    language:str=''
    vocal_description:str=Field(default='',max_length=220)
    role:str=Field(pattern='^(train|held|exclude)$')
class TextSize(Edit):
    duration:float=Field(default=60,gt=0)

@app.post('/text-size')
def text_size(d:TextSize):
    try:return textfit.measure(textfit.normalized(d.model_dump()))
    except ValueError as exc:raise HTTPException(400,str(exc)) from exc

@app.get('/dataset-size')
def dataset_size(n:str):
    try:return [textfit.measure(textfit.normalized(row)) for row in tracks(n)]
    except ValueError as exc:raise HTTPException(400,str(exc)) from exc

@app.post('/edit')
def edit(n:str,i:int,d:Edit):
    with lock:
        check(active()!=dict(action='Captioning',name=n),'Wait until captioning finishes')
        a=tracks(n)
        check(0<=i<len(a),'Track missing')
        a[i].update(d.model_dump())
        save(library(n),a)
@app.post('/import')
def upload(n:str,files:list[UploadFile]):
    with lock:
        check(active()!=dict(action='Captioning',name=n),'Wait until captioning finishes')
        rows=tracks(n)
        texts={Path(f.filename).stem.casefold():f.file.read(100000).decode('utf-8-sig',errors='replace') for f in files if f.filename.lower().endswith('.txt')}
        added=[]; skipped=[]
        for f in files:
            src=Path(f.filename)
            if src.suffix.lower() not in ('.wav','.flac','.mp3','.ogg'): continue
            p=library(n).parent/(uuid.uuid4().hex+src.suffix.lower())
            check(shutil.disk_usage(R).free>(f.size or 0)+5*2**30,'Insufficient disk space')
            with p.open('xb') as out:shutil.copyfileobj(f.file,out)
            try:
                info=sf.info(p)
                check(10<=info.duration<=600 and info.channels<=2,'Expected 10–600 seconds mono/stereo')
                h=hashlib.sha256()
                with p.open('rb') as data:
                    for part in iter(lambda:data.read(2**20),b''):h.update(part)
                check(all(s['sha256']!=h.hexdigest() for s in rows),'Duplicate')
                key=src.stem.casefold()
                raw=texts.get(key,'')
                meta,sep,ly=raw.partition('lyrics:')
                d={k.strip():v.strip() for k,v in (l.split(':',1) for l in meta.splitlines() if ':' in l)}
                caption=texts.get(key+'.caption',d.get('caption',''))
                lyrics=texts.get(key+'.lyrics',ly if sep else ('' if 'caption' in d else raw))
                if d.get('is_instrumental','').lower()=='true':lyrics='[Instrumental]'
                rows.append(dict(name=src.stem,path=str(p),duration=info.duration,sha256=h.hexdigest(),caption=caption.strip(),lyrics=lyrics.strip(),bpm=int(float(d['bpm'])) if d.get('bpm') else None,keyscale=d.get('key',''),language=d.get('language',''),timesignature=d.get('signature','').split('/')[0],role='train'))
                added.append(src.name)
            except Exception as e:
                skipped.append(src.name+' · '+str(e))
                p.unlink(missing_ok=True)
        save(library(n),rows)
        return dict(added=len(added),skipped=skipped)


proc=None
render_job=None
current={}
def external():
    for item in psutil.process_iter(['name','cmdline']):
        args=item.info['cmdline'] or []
        if 'python' not in (item.info['name'] or '').lower() or len(args)<5:continue
        if not args[-4].replace(chr(92),'/').endswith('studio/worker.py'):continue
        try:
            if Path(item.cwd()).resolve()==R:return dict(action=args[-3],name=args[-2])
        except (OSError,psutil.Error):continue
    return {}
def active():
    if proc and proc.poll() is None:return current
    return external()
def idle():
    check(not active(),'GPU job already active. Wait for it to finish.')
    check(shutil.disk_usage(R).free>5*2**30,'Free at least 5 GiB first')
def start(action,n,path=''):
    global proc,current,render_job
    with lock:
        idle()
        current=dict(action=action,name=n)
        with open('logs/studio.txt','w',encoding='utf8') as f:
            proc=subprocess.Popen([sys.executable,'-X','utf8','-u','studio/worker.py',action,n,str(path)],stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        render_job=(Path(path),time.time(),proc,action,n) if action in ('Generating','Filtering') else None
        return current
PRESETS={'flash-audiotok-lm':'HoppouAI LM','flash-audiotok-v1':'HoppouAI v1','wannabe-v3':'Wannabe V3'}
SUFFIX={'flash-audiotok-lm':'LM','flash-audiotok-v1':'FlashV1','wannabe-v3':'WannabeV3'}
class Train(BaseModel):
    omit_oversize:bool=False
    target:str=Field(default='',pattern='^(lm|dit|both)?$')
    tokenizers:list[str]|None=None
    checkpointing:str=Field(default='full',pattern='^(full|auto)$')
    dit_checkpointing:str=Field(default='full',pattern='^(full|auto)$')
    margin:float=Field(default=2.5,ge=1,le=8)
    dit_margin:float=Field(default=2.5,ge=1,le=8)
    dit_alpha:int|None=Field(default=None,ge=1,le=256)
    dit_merge:bool=True
    dit_patience:int=Field(default=2,ge=0,le=40)
    dit_language:str=Field(default='en',pattern='^[a-z]{2,3}$')
    sample_use_dit:bool=False
    v4:bool=True
    score_share:int=Field(default=0,ge=0,le=100)
    add_dit:bool=False
    dit_epochs:int=Field(default=4,ge=1,le=40)
    dit_rank:int=Field(default=16,ge=1,le=64)
    dit_encoder:str=Field(default='acespec',pattern='^(acespec|ms2|luni)$')
    dit_window:float=Field(default=12.8,ge=4,le=40)
    dit_lr:float=Field(default=.0001,gt=0,le=.01)
    dit_scale:float=Field(default=1,ge=.01,le=2)
    tokenizer:str='flash-audiotok-lm'
    hq:bool=False
    dataset:str
    name:str
    trigger:str=Field(default="",max_length=96)
    epochs:int=Field(default=40,ge=1,le=500)
    rank:int=Field(default=32,ge=1,le=128)
    alpha:int=Field(default=32,ge=1,le=256)
    dropout:float=Field(default=.05,ge=0,lt=1)
    lr:float=Field(default=.00005,gt=0,le=.01)
    accum:int=Field(default=2,ge=1,le=64)
    seed:int=Field(default=42,ge=0,le=2147483647)
    limit:int=Field(default=6144,ge=1024,le=6144)
    patience:int=Field(default=4,ge=1,le=500)
    refit:bool=True
    sample_base:bool=False
    sample_end:bool=False
    sample_every:int=Field(default=0,ge=0,le=500)
    sample_duration:int=Field(default=30,ge=10,le=600)
    sample_seed:int=Field(default=42,ge=0,le=2147483647)
    sample_scale:float=Field(default=.75,gt=0,le=2)
    sample_caption:str=''
    sample_lyrics:str=''
    warmup:float=Field(default=.05,ge=0,le=.5)
    decay:float=Field(default=.01,ge=0,le=1)
    clip:float=Field(default=1,ge=.01,le=10)
    save_every:int=Field(default=2,ge=1,le=500)
    schedule:str=Field(default='cosine',pattern='^(cosine|constant|linear)$')
    lyrics_mode:str=Field(default='full',pattern='^(full|optional|omit)$')
    shorten:float=Field(default=0,ge=0,le=1)
@app.get('/training-options')
def training_options():
    return dict(tokenizers=[dict(id=k,label=v,ready=paths.tokenizer_ready(k),suffix=SUFFIX[k]) for k,v in PRESETS.items()],
                encoder=paths.encoder_ready(),scores=components.ready()['scores'],
                dit=all((R/'models/dit'/f).exists() for f in ('weights.safetensors','config.json','tokenizer/tokenizer.json')),
                lm=(R/'models/lm/config.json').is_file(),benchmark=read(R/'logs/recommendation.json') if (R/'logs/recommendation.json').is_file() else None)

def training_plan(d):
    target=d.target or ('both' if d.add_dit else 'lm')
    lm=target!='dit'
    dit=target!='lm'
    keys=d.tokenizers if d.tokenizers is not None else (list(PRESETS) if d.tokenizer=='all' else [d.tokenizer])
    check(keys and len(set(keys))==len(keys) and all(k in PRESETS for k in keys),'Select distinct audio tokenizers')
    opt=training_options()
    check(all(paths.tokenizer_ready(k) for k in keys),'Selected tokenizer missing. Run Setup.bat.')
    check(not lm or opt['lm'],'Missing Flash LM. Run Setup.bat.')
    check(not dit or opt['dit'],'Missing Flash DiT. Run Setup.bat.')
    check(not dit or d.dit_encoder!='luni' or components.ready()['luni'],'Install Luni in Settings first.')
    check(not dit or d.dit_encoder!='ms2' or components.ready()['ms2'],'Install MS2 in Settings first.')
    check(not ((dit and d.dit_encoder=='acespec') or 'flash-audiotok-lm' in keys) or opt['encoder'],'Missing audio encoder. Run Setup.bat.')
    check(not lm or not d.score_share or opt['scores'],'Install score extraction in Settings first.')
    check(len(d.name)<=43 and name(d.name),'Choose a unique run name up to 43 characters')
    if d.target or d.score_share or dit:d.v4=True
    if d.hq:
        d.rank=d.alpha=64 if d.v4 else 32
        d.lr=.00005
        d.epochs=40
        d.patience=4
        d.accum=2
        d.limit=6144
        d.dropout=d.warmup=.05
        d.decay=.01
        d.clip=1
        d.schedule='cosine'
        d.lyrics_mode='full'
        d.shorten=.25
        d.save_every=8
        d.refit=True
    if lm:
        check(d.trigger.strip(),'Enter a trigger phrase')
        if d.sample_every or d.sample_base or d.sample_end:
            check(d.sample_caption.strip() and d.sample_lyrics.strip(),'Enter a sample description and lyrics or choose instrumental')
            d.sample_caption=textfit.clean(d.sample_caption)
            d.sample_lyrics=textfit.clean(d.sample_lyrics)
            size=len(d.sample_caption)+len(d.sample_lyrics)
            check(size<4000,f'Listening preview uses {size}/3999 characters. Shorten the sample only or disable previews.')
        if d.sample_use_dit:check(dit and d.dit_merge,'Combined samples need a merged DiT')
    rows=[dict(s) for s in tracks(d.dataset) if s['role']!='exclude']
    check(any(s['role']=='train' for s in rows),'Select at least one training song')
    for s in rows:
        check(s['caption'].strip() and (s['lyrics'].strip() or (not dit and d.lyrics_mode=='omit')),s['name']+' needs a caption and lyrics or Instrumental')
        check(Path(s['path']).is_file(),s['name']+' is missing')
    try:
        timing=textfit.reviewed(library(d.dataset).parent,analysis_dir(d.dataset),tracks(d.dataset))
        rows,notes=textfit.prepare(rows,timing,d,lm,dit)
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc
    clip_size=sum(row['duration']*48000*8 for row in rows if 'clip_start' in row)
    required=5+len(keys)*((7 if d.dit_merge else 1) if dit else 0)+len(keys)*(4 if lm else 0)
    required+=int((clip_size*len(keys)*(int(lm)+int(dit))+2**30-1)//2**30)
    check(shutil.disk_usage(R).free>required*2**30,f'Allow {required} GiB free for this queue')
    plans=[]
    for k in keys:
        a=d.name+('-'+SUFFIX[k] if len(keys)>1 else '')
        common=dict(d.model_dump(),text_notes=notes,full_conditioning=True,tokenizer=k,tokenizers=None,add_dit=dit,target=target,trigger=d.trigger.strip())
        if dit:
            config=dict(common,name=a+'-DiT',dit_only=True,rank=d.dit_rank,alpha=d.dit_alpha or d.dit_rank,lr=d.dit_lr,epochs=d.dit_epochs,checkpointing=d.dit_checkpointing,margin=d.dit_margin,refit=False,score_share=0,sample_end=False,sample_every=0,sample_base=False,trigger='')
            plans.append((config,[dict(s,language=s.get('language') or d.dit_language) for s in rows]))
        if lm:
            plans.append((dict(common,name=a,dit_only=False,sample_dit=a+'-DiT' if d.sample_use_dit else ''),rows))
    for cfg,_ in plans:
        check(not (J/name(cfg['name'])).exists(),cfg['name']+' already exists. Choose a new run name.')
    return plans,required

@app.post('/train/preview')
def preview_train(d:Train):
    plans,space=training_plan(d)
    return dict(free_required=space,notes=plans[0][0]['text_notes'],runs=[dict(name=c['name'],target='DiT' if c['dit_only'] else 'LM',rank=c['rank'],tokenizer=c['tokenizer'],tracks=len(r)) for c,r in plans])

@app.post('/train')
def train(d:Train):
    with lock:
        plans,_=training_plan(d)
        queued=[]
        created=[]
        try:
            for cfg,rows in plans:
                w=J/cfg['name']
                w.mkdir()
                created.append(w)
                for sub in ['configs','logs','dataset','output']:(w/sub).mkdir()
                save(w/'configs/training.json',cfg)
                save(w/'songs.json',textfit.materialize(rows,w/'dataset'))
                queued.append(w.name)
            enqueue([dict(action='Training',name=a) for a in queued])
        except Exception as error:
            for w in created:
                if w.resolve().parent==J.resolve():shutil.rmtree(w)
            if isinstance(error,ValueError):raise HTTPException(400,str(error)) from error
            raise
        return dict(queued=queued)

@app.post('/benchmark')
def benchmark(d:Train):
    with lock:
        idle()
        check(not queue_state()['pending'],'Wait for queued jobs before benchmarking')
        check(d.target in ('lm','dit','both') and d.tokenizers and len(d.tokenizers)==1,'Benchmark one tokenizer at a time')
        d.name='Test-'+uuid.uuid4().hex[:12]
        d.dit_merge=d.sample_use_dit=d.sample_end=d.sample_base=False
        d.sample_every=d.score_share=0
        plans,_=training_plan(d)
        w=R/'logs'/d.name
        w.mkdir()
        signature=[d.target,d.rank,d.limit,d.accum,d.dit_rank,d.dit_window]
        save(w/'request.json',dict(gpu=gpu.get('name',''),signature=signature,items=[dict(config=c,songs=textfit.materialize(rows,w/c['name'])) for c,rows in plans]))
        return start('Benchmark',d.name,w)


@app.post('/control')
def control(n:str,action:str):
    with lock:
        w=folder(n)
        if read(w/'configs/training.json').get('dit_only') and active()==dict(action='Training',name=n):
            mark=w/'dit/pause'
            check(mark.parent.exists(),'DiT loading')
            if action=='pause':mark.touch()
            elif action=='resume':mark.unlink(missing_ok=True)
            else:check(False,'Invalid control')
            return
        if action=='pause':
            check(active()==dict(action='Training',name=n),'No matching active run')
            set_hold(True)
            (w/'pause').touch()
        elif action=='resume':
            idle()
            (w/'pause').unlink(missing_ok=True)
            answer=start('Training',n,w)
            set_hold(False)
            return answer
        else:check(False,'Invalid control')
@app.post('/components')
def install_component(key:str,noncommercial:bool=False):
    with lock:
        check(key in components.TOOLS,'Unknown component')
        check(key!='scores' or noncommercial,'Confirm non-commercial use for SheetSage2')
        idle()
        q=queue_state()
        check(not q.get('running') and not q['pending'],'Wait for the training queue to finish.')
        check(not components.ready()[key],'Already installed')
        check(shutil.disk_usage(R).free>(6+components.TOOLS[key])*2**30,'Free more disk space before installing.')
        return start('Installing',key)

@app.post('/caption')
def caption(n:str,install:bool=False):
    with lock:
        if install:
            check(shutil.disk_usage(R).free>13*2**30,'Need 13 GiB free including reserve')
            return start('Download',n)
        check(captioner.installed(),'Download captioner first')
        rows=tracks(n)
        root=D/name(n)/('caption-'+uuid.uuid4().hex)
        root.mkdir()
        for i,s in enumerate(rows):
            if not s['caption'].strip() and s['duration']>=20 and s['role']!='exclude':
                p=Path(s['path'])
                os.link(p,root/(str(i)+p.suffix))
        check(any(root.iterdir()),'No uncaptioned tracks of 20 seconds or longer')
        return start('Captioning',n,root)
def tail(p):
    if not p.exists():return ''
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-3500))
        return f.read().decode('utf8','replace')[-2500:]
gpu={}
def telemetry():
    while True:
        try:
            a=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True,creationflags=subprocess.CREATE_NO_WINDOW).splitlines()[0].split(', ')
            gpu.update(zip(['name','used','total','temp','util','power'],a))
        except Exception:gpu.clear()
        time.sleep(6)
threading.Thread(target=telemetry,daemon=True).start()
@app.get('/status')
def status(n:str=''):
    available=jobs()
    if not n:n=available[-1] if available else ''
    w=folder(n) if n else R
    rows=events(w)
    running=active()
    tracksfile=w/('dataset/manifest.json' if w==R else 'songs.json')
    cfg=read(w/'configs/training.json') if n else {}
    stem_progress=[]
    for req in R.glob('output/stems/*/request.json'):
        if (req.parent/'complete.json').exists():continue
        info=read(req)
        initial=False
        log=R/'logs/studio.txt'
        if not initial and running.get('action')!='Separating':continue
        matches=re.findall(r'(?:Vocal extraction|Separated) (\d+) %',tail(log))
        if initial and time.time()-log.stat().st_mtime>240:continue
        stem_progress.append(dict(track=info['song']['name'],device=info['device'],model=info.get('method','demucs'),percent=int(matches[-1]) if matches else 0))
    job=render_job
    progress=render_progress.report(job[0],job[1],job[2].poll(),job[3],job[4]) if job else None
    return dict(render_progress=progress,components=components.ready(),selected=n,dit_models=[p.parent.parent.name for p in J.glob('*/merged/ready.json')],queue=queue_state(),presets=PRESETS,stem_progress=stem_progress,job=running,last=current,exit=proc.poll() if proc else None,paused=(w/'pause').exists() or (w/'dit/pause').exists(),gpu=gpu,ram=psutil.virtual_memory().percent,free=round(shutil.disk_usage(R).free/2**30,1),jobs=jobs(),config=cfg,datasets=[p.parent.name for p in D.glob('*/tracks.json')],tracks=len(read(tracksfile)) if n else 0,events=rows[-5000:],captioner=captioner.installed(),download=round(100*captioner.fetched_bytes()/captioner.total_bytes()),log=tail(R/'logs'/('analyzer.txt' if running.get('action')=='Analyzing' and proc is None else 'run.txt' if running.get('action')=='External run' or (not current and w==R) else 'studio.txt')))
@app.get('/files')
def inventory():
    return [dict(tokenizer=PRESETS.get(read(J/k.split('/')[1]/'configs/training.json').get('tokenizer','flash-audiotok-lm'),'Other') if k.startswith('projects/') else 'HoppouAI LM',trigger=read(J/k.split('/')[1]/'configs/training.json').get('trigger','') if k.startswith('projects/') else '',mp3=mp3_levels(p) if p.name=='music.wav' else [],filtered=filtered(p) if p.name=='music.wav' else [],id=k,size=p.stat().st_size,date=p.stat().st_mtime,settings=read(p.parent/'settings.json') if p.suffix=='.wav' and (p.parent/'settings.json').exists() else None) for k,p in files().items()]
@app.get('/adapters')
def adapters():
    out=[]
    for f in J.glob('*/dit/*.safetensors'):
        w=f.parent.parent
        if not (w/'configs/training.json').exists():continue
        ready=w/'merged/ready.json'
        merged=read(ready) if ready.exists() else {}
        out.append(dict(id=f.relative_to(R).as_posix(),name=w.name,tokenizer=PRESETS.get(read(w/'configs/training.json')['tokenizer']),merged=merged.get('file')==f.name,scale=merged.get('strength'),size=f.stat().st_size))
    return out
@app.get('/dit-file')
def dit_file(id:str):
    check(any(x['id']==id for x in adapters()),'Unknown DiT')
    return FileResponse(R/id,filename=Path(id).name)
FilterLevel=float|Literal['luni']
def version_file(p,v,ext):
    return p.with_name(('luni' if v=='luni' else f'hissy-{v}' if v else 'music')+'.'+ext)

def filtered(p):
    return [v for v in (0.5,1.0,1.5,'luni') if version_file(p,v,'wav').is_file()]

def mp3_levels(p):
    return [v for v in (0,0.5,1.0,1.5,'luni') if version_file(p,v,'mp3').is_file()]

@app.get('/mp3')
def mp3_file(id:str,strength:FilterLevel=0):
    p=files().get(id)
    check(p and p.name=='music.wav' and strength in mp3_levels(p),'MP3 unavailable')
    track=version_file(p,strength,'mp3')
    return FileResponse(track,media_type='audio/mpeg',filename=audio_name(p,strength)+'.mp3')

@app.get('/filtered')
def filtered_file(id:str,strength:FilterLevel):
    p=files().get(id)
    check(p and p.name=='music.wav' and strength in filtered(p),'Filtered audio unavailable')
    return FileResponse(version_file(p,strength,'wav'))

@app.post('/filter')
def filter_song(id:str,strength:FilterLevel):
    with lock:
        p=files().get(id)
        check(p and p.name=='music.wav' and strength in (0.5,1.,1.5,'luni'),'Choose a generated WAV and a supported strength.')
        check(components.ready()['luni' if strength=='luni' else 'hissyfilter'],'Install the selected filter in Settings first.')
        check(strength not in filtered(p),'This version is already in Library.')
        check(not queue_state().get('running'),'Wait for queue to finish.')
        return start('Filtering',str(strength),str(p))

class Render(BaseModel):
    song_title:str=Field(default='',max_length=120)
    save_mp3:bool=False
    lm_base:str=Field(default='flash',pattern='^(flash|king-balance|king-diverse)$')
    hissyfilter:FilterLevel=0.0
    dit:str=''
    adapter:str=''
    scale:float=Field(ge=0,le=2)
    caption:str=Field(min_length=1,max_length=3200)
    lyrics:str=Field(max_length=4000)
    duration:int=Field(ge=10,le=600)
    seed:int=Field(ge=0,le=2147483647)
    sampler:str=Field(pattern='^(midpoint|euler|ab3)$')
    steps:int=Field(ge=1,le=100)
    cfg_scale:float=Field(ge=1,le=20)
    temperature:float=Field(ge=.05,le=2)
    top_k:int=Field(ge=1,le=1000)
    top_p:float=Field(gt=0,le=1)
    penalty:float=Field(ge=1,le=2)
    window:int=Field(ge=0,le=100)
    abc:bool
    language:str=Field(default='',pattern='^([a-z]{2,3})?$')
    keyscale:str=Field(default='',max_length=40)
    timesignature:str=Field(default='',max_length=10)
    bpm:int|None=Field(default=None,ge=1,le=300)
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

from fastapi import Form as _Form
_cover_job=dict(state='idle',message='',file='',name='')

def _cover_worker(song,score_path):
    import os as _os,subprocess as _sp,sys as _sys,json as _j
    st=_cover_job
    try:
        env=dict(_os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1')
        (R/'logs').mkdir(exist_ok=True)
        log=open(R/'logs'/'cover-score.log','w',encoding='utf-8',errors='replace')
        p=_sp.Popen([(str(R/'.venv'/'Scripts'/'python.exe') if (R/'.venv'/'Scripts'/'python.exe').is_file() else _sys.executable),'-u','-m','backend.scores'],cwd=str(R/'trainer-v4'),env=env,text=True,encoding='utf-8',
                    stdin=_sp.PIPE,stdout=_sp.PIPE,stderr=log,creationflags=getattr(_sp,'CREATE_NO_WINDOW',0))
        p.stdin.write(_j.dumps([song])+'\n')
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

@app.post('/render')
def render(d:Render):
    return render_parts([d])

@app.post('/render-parts')
def render_parts(entries:list[Render]):
    check(1<=len(entries)<=12,'Queue between 1 and 12 songs at once.')
    with lock:
        q=queue_state()
        items=[]
        for d in entries:
            check(shutil.disk_usage(R).free>5*2**30,'Free at least 5 GiB first')
            check(d.lm_base=='flash' or components.ready().get(d.lm_base),'Install the selected King model in Settings first.')
            check(d.lm_base=='flash' or not d.abc,'King models require ABC off.')
            if d.dit=='@lvw':
                check(components.ready()['lvw'],'Install LvW in Settings first.')
                check(d.sampler=='euler' and d.steps==4,'LvW requires 4 Euler steps.')
            elif d.dit:check((J/name(d.dit)/'merged/ready.json').is_file(),'Merged DiT unavailable')
            check(not d.adapter or (d.adapter in files() and d.adapter.endswith('.safetensors')),'Unknown adapter')
            check(len(d.lyrics)+len(d.caption)<4000,'Shorten caption or lyrics')
            check(d.hissyfilter in (0,.5,1.,1.5,'luni'),'Unsupported strength')
            check(not d.hissyfilter or components.ready()['luni' if d.hissyfilter=='luni' else 'hissyfilter'],'Install the selected filter in Settings first.')
            check(d.caption.strip() and d.lyrics.strip(),'Enter a description and lyrics.')
            check(not d.score_file or d.score_file in [x['file'] for x in _cover_scores()],'Unknown cover score')
        for d in entries:
            p=R/'logs'/('request-'+uuid.uuid4().hex+'.json')
            save(p,d.model_dump())
            item=dict(action='Generating',name=p.stem,request=p.name,title=d.song_title.strip() or 'Untitled song',
                      lm=d.lm_base,adapter=Path(d.adapter).stem if d.adapter and d.scale else '',dit=d.dit,
                      duration=d.duration,mp3=d.save_mp3,created=time.time())
            items.append(item)
        q['pending'].extend(items)
        save(Q,q)
        return dict(queued=[j['title'] for j in items],request=items[0]['request'])

@app.get('/stems')
def stems():
    result=[]
    for f in sorted(R.glob('output/stems/*/complete.json'),key=lambda f:-f.stat().st_mtime):
        d=read(f)
        result.append(dict(id=f.parent.name,track=d['song']['name'],seconds=d['seconds'],rate=d['rate'],device=d['device'],model=d['model'],overlap=d.get('overlap')))
    return result
def stemfile(id,k):
    check(k in ('Vocals','Instrumental'),'Invalid stem')
    p=R/'output/stems'/name(id)
    check((p/'complete.json').exists(),'Missing audio')
    return p/(k+'.wav')
@app.get('/stem')
def streamstem(id:str,k:str):
    return FileResponse(stemfile(id,k),media_type='audio/wav')
@app.post('/separate')
def separate(n:str,i:int,device:str,method:str="roformer",overlap:int=4):
    with lock:
        check(components.ready()['stems'],'Install stems in Settings first.')
        idle()
        music(n,i)
        check(device in ('cuda','cpu'),'Choose CPU or CUDA')
        check(method in ('demucs','roformer') and overlap in (2,4,8),'Invalid separation settings')
        song=tracks(n)[i]
        p=R/'output/stems'/uuid.uuid4().hex
        p.mkdir(parents=True)
        save(p/'request.json',dict(song=song,device=device,method=method,overlap=overlap))
        return start('Separating',n,p/'request.json')
@app.post('/addstem')
def addstem(n:str,id:str,k:str):
    with lock:
        check(active()!=dict(action='Captioning',name=n),'Wait for captions')
        p=stemfile(id,k)
        d=read(p.parent/'complete.json')
        rows=tracks(n)
        digest=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(2**20),b''):digest.update(chunk)
        check(not any(r['sha256']==digest.hexdigest() for r in rows),'Already in dataset')
        s=d['song']
        s.update(path=str(p),name=s['name']+' · '+k,duration=d['seconds'],role='train',sha256=digest.hexdigest(),caption='')
        if k=='Instrumental':
            s.update(lyrics='[Instrumental]',language='',vocal_description='')
        elif s['lyrics']=='[Instrumental]':s['lyrics']=''
        rows.append(s)
        save(library(n),rows)
        return len(rows)-1
# Serial queue, local workspace only
Q=R/'logs/studio-queue.json'
def queue_state():
    with lock:return read(Q) if Q.exists() else {'hold':False,'pending':[],'history':[]}
def enqueue(entries):
    with lock:
        q=queue_state()
        q['pending'].extend(entries)
        save(Q,q)
def set_hold(value):
    with lock:
        q=queue_state()
        q['hold']=value
        save(Q,q)
@app.post('/queue')
def queue_action(hold:bool):
    set_hold(hold)
@app.post('/queue-song')
def queue_song(request:str,move:Literal['up','remove']):
    with lock:
        q=queue_state()
        pending=q['pending']
        i=next((i for i,j in enumerate(pending) if j['action']=='Generating' and j.get('request')==request),None)
        check(i is not None,'This song is no longer waiting.')
        if move=='remove':pending.pop(i)
        else:
            check(i>0,'Already first in the queue.')
            pending[i-1],pending[i]=pending[i],pending[i-1]
        save(Q,q)

def dispatcher():
    while True:
        time.sleep(4)
        try:
            with lock:
                q=queue_state()
                if active():continue
                if q.get('running'):
                    item=q.pop('running')
                    status=proc.poll() if proc and current.get('name')==item['name'] else None
                    if item['action']=='Training':
                        w=folder(item['name'])
                        if (w/'pause').exists():status='paused'
                        elif status is None:
                            expected='final' if read(w/'configs/training.json')['refit'] and any(s['role']=='held' for s in read(w/'songs.json')) else 'train'
                            status=0 if any(e.get('completed')==expected for e in events(w)) else 'interrupted'
                    elif status is None:
                        status='interrupted'
                    q['history'].append(dict(item,result=status,finished=time.time()))
                    if status=='interrupted' or status=='paused':q['hold']=True
                    if (R/'logs/studio.txt').exists():shutil.copyfile(R/'logs/studio.txt',R/'logs'/(name(item['name'])+'-last.txt'))
                    save(Q,q)
                if q['hold'] or not q['pending']:continue
                item=q['pending'][0]
                path=folder(item['name']) if item['action']=='Training' else R/'logs'/item['request']
                start(item['action'],item['name'],path)
                q['running']=dict(q['pending'].pop(0),started=time.time())
                save(Q,q)
        except Exception as e:
            print('Queue error',repr(e),flush=True)
            set_hold(True)
def analysis_dir(n):
    return R/'studio/analysis'/name(n)
@app.post('/analyze')
def analyze(n:str):
    with lock:
        check(components.ready()['analysis'],'Install analysis in Settings first.')
        idle()
        w=analysis_dir(n)
        rows=[s for s in tracks(n) if s['role']!='exclude' and s['lyrics'].strip() not in ('','[Instrumental]')]
        check(rows,'Enter lyrics first')
        if (w/'songs.json').exists():
            check([(s['sha256'],s['lyrics']) for s in read(w/'songs.json')]==[(s['sha256'],s['lyrics']) for s in rows],'Snapshot changed. Copy to a new dataset to keep your old review.')
        check(not (w/'proposals.json').exists(),'Analysis already completed. Open review.')
        w.mkdir(exist_ok=True,parents=True)
        save(w/'songs.json',rows)
        return start('Analyzing',n,w)
@app.get('/review')
def review(n:str):
    w=analysis_dir(n)
    rows=read(w/'songs.json') if (w/'songs.json').exists() else []
    f=w/'review.json' if (w/'review.json').exists() else w/'proposals.json'
    return dict(progress=read(w/'progress.json') if (w/'progress.json').exists() else None,tracks=[dict(name=s['name'],duration=s['duration']) for s in rows],lines=read(f) if f.exists() else None)
@app.get('/listen')
def listen(n:str,i:int,vocal:bool):
    w=analysis_dir(n)
    rows=read(w/'songs.json')
    check(0<=i<len(rows),'Missing track')
    p=w/f'{i}.wav' if vocal else Path(rows[i]['path'])
    return FileResponse(p)
@app.post('/review')
def save_review(n:str,i:int,lines:list[dict]):
    with lock:
        w=analysis_dir(n)
        a=review(n)
        check(a['lines'] and 0<=i<len(a['lines']),'No analysis')
        check(len(lines)==len(a['lines'][i]),'Invalid line count')
        for d,r in zip(lines,a['lines'][i]):
            check(0<=d['start']<d['end']<=a['tracks'][i]['duration']+.05,'Check the line times')
            check(d['voice'] in ('A','B','?','Both') and d['language'] in ('no','da','en','fi','is','sv','unknown','other'),'Invalid label')
            check(isinstance(d['text'],str) and len(d['text'])<=4000,'Bad lyrics')
            for k in ['voice','language','text','start','end','approved']:r[k]=d[k]
        save(w/'review.json',a['lines'])
@app.post('/review-export')
def export(n:str,target:str):
    with lock:
        a=review(n)
        check(a['lines'],'Analyze first')
        p=library(target)
        check(not p.parent.exists(),'Use a new name')
        rows=read(analysis_dir(n)/'songs.json')
        for s,lines in zip(rows,a['lines']):
            if not lines:continue
            corrected=[];section=None
            for line in lines:
                if line['section'] and section!=line['section']:
                    section=line['section']
                    corrected.append('['+section+']')
                corrected.append(line['text'])
            if all(l['approved'] for l in lines):
                s['lyrics']='\n'.join(corrected)
                codes={l['language'] for l in lines}-{'unknown','other'}
                if len(codes)==1:s['language']=codes.pop()
                else:s['language']=''
                s['vocal_description']=''
                if len({l['voice'] for l in lines}-{'?'})>1 or any(l['voice']=='Both' for l in lines):
                    s['vocal_description']='Alternating or layered vocals'
        check(any(ls and all(l['approved'] for l in ls) for ls in a['lines']),'Approve all lyrics of at least one track first')
        p.parent.mkdir()
        save(p,rows)
        save(p.parent/'timeline.json',a['lines'])
        return dict(dataset=target)


if __name__=='__main__':
    threading.Thread(target=dispatcher,daemon=True).start()
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=port,access_log=False)
