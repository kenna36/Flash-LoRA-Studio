from pathlib import Path
import os,sys,subprocess,json,time
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'trainer-v4'))
from backend import captioner
action,n,where=sys.argv[1:]
w=Path(where)
def read(p):return json.loads(p.read_text('utf8'))
def execute(env,*args):
    subprocess.run([str(R/env/'Scripts/python.exe'),'-X','utf8','-u',*args],check=True)
def apply_filter(src,level):
    if level=='luni':
        target=src.with_name('luni.wav')
        execute('.venv','studio/variants.py',str(src),str(target))
    else:
        target=src.with_name(f'hissy-{level}.wav')
        execute('.venv','studio/flash_tools.py',str(src),str(target),str(level))
    return target
if action=='Installing':execute('.venv','studio/components.py',n)
elif action=='Benchmark':execute('.venv','scripts/benchmark.py',str(w))
elif action=='Analyzing':
    execute('.venv','studio/analyze.py',str(w))
    if (R/'studio/align.py').exists():execute('.venv','studio/align.py',str(w))
elif action=='Separating':execute('.venv','studio/separate.py',str(w))
elif action=='Download':captioner.fetch()
elif action=='Captioning':
    captioner.start(str(w),vram_gb=10)
    while captioner.busy():
        print(captioner.job(),flush=True)
        time.sleep(3)
    f=w.parent/'tracks.json'
    rows=read(f)
    for p in w.glob('*.caption.txt'):
        s=rows[int(p.name.split('.')[0])]
        if not s['caption'].strip():s['caption']=p.read_text('utf8').strip()
    tmp=f.with_suffix('.writing')
    tmp.write_text(json.dumps(rows,ensure_ascii=False),'utf8')
    tmp.replace(f)
    job=captioner.job()
    print(job)
    if job.get('error') or job.get('failed'):sys.exit(1)
elif action=='Training':
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    from sampling import training
    cfg=read(w/'configs/training.json')
    if cfg.get('dit_only'):
        execute('.venv','scripts/v4_dit.py',str(w))
    else:
        if cfg.get('score_share'):
            import shutil
            scores=w/'scores'
            scores.mkdir(exist_ok=True)
            if not (scores/'snapshot.done').exists():
                execute('.venv','scripts/v4_scores.py',str(w))
                (scores/'snapshot.done').touch()
        training(w,execute)
elif action=='Filtering':
    version=apply_filter(w,n)
    if w.with_suffix('.mp3').is_file():execute('.venv','studio/export_mp3.py',str(version))
elif action=='Generating':
    execute('.infer','studio/render.py',str(w))
    request=read(w)
    strength=request.get('hissyfilter',0)
    if strength or request.get('save_mp3'):
        src=next((R/'output/samples'/('studio-'+w.stem[-10:])).glob('*/music.wav'))
    if strength:
        w.with_suffix('.filtering').touch()
        version=apply_filter(src,strength)
    if request.get('save_mp3'):
        tracks=[src]
        if strength:tracks.append(version)
        execute('.venv','studio/export_mp3.py',*map(str,tracks))
print('Finished',action,n)
