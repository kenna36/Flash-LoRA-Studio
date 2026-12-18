"""One isolated DiT job. Only merge into the project's own model folder."""
import sys,json,shutil,os,math
from pathlib import Path
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'trainer-v4'))
from backend import train_dit,flash_dit,train
import torch
torch.set_num_threads(5)
w=Path(sys.argv[1]).resolve()
def read(p):return json.loads(p.read_text('utf8'))
cfg=read(w/'configs/training.json')
rows=read(w/'songs.json')
assert not flash_dit.check_model_dir(R/'models')
assert shutil.disk_usage(w).free>(10 if cfg.get("dit_merge",True) else 5)*2**30
assert (w.parent==R/'projects' and cfg['dit_only'])
job=w/'dit'
job.mkdir(exist_ok=True)
params=dict(full_conditioning=cfg.get('full_conditioning',False),dit_encoder=cfg.get('dit_encoder','acespec'),model_dir=str(R/'models'),songs=rows,tokenizer=cfg['tokenizer'],rank=cfg['rank'],alpha=cfg['alpha'],lr=cfg['lr'],epochs=cfg['epochs'],save_every=1,val_every=1,seed=cfg['seed'],window=round(cfg['dit_window']*25),keep_best=True,patience=cfg.get("dit_patience",2),min_delta=.002,checkpointing=cfg.get('checkpointing','full'))
(job/'config.json').write_text(json.dumps(params,indent=2),'utf8')
orig=train.Run.emit
def emit(self,kind,**data):
    orig(self,kind,**data)
    if kind=='step':event=dict(phase='train',kept=data.get('kept'),epoch=data['epoch'],step=data['step'],total=data['total'],lr=data['lr'],loss=data['loss'],peak=data['peak_gb'],reserved=data['reserved_gb'],seconds=data['eta_min']*60/max(1,data['total']-data['step']))
    elif kind=='val':
        if not all(math.isfinite(data[x]) for x in ('held','train') if x in data):raise ArithmeticError('Nonfinite DiT validation')
        event=dict(epoch=data['epoch'],train=data['train'],held=[data['held']] if 'held' in data else [])
    else:event={'dit':kind,'details':data}
    import time
    event["time"]=time.time()
    with (w/'logs/events.jsonl').open('a') as f:print(json.dumps(event),file=f)
train.Run.emit=emit
from backend import memory
memory.MARGIN=int(cfg.get('margin',2.5)*2**30)
train_dit.main(str(job))
events=[json.loads(line) for line in (job/'progress.jsonl').read_text('utf8').splitlines()]
if events[-1]['t']=='stopped':sys.exit(0)
assert events[-1]['t']=='done',events[-1]
best=job/next(e['file'] for e in reversed(events) if e['t']=='saved')
assert best.exists()
if not cfg.get('dit_merge',True):
    with (w/'logs/events.jsonl').open('a') as f:print(json.dumps(dict(completed='train',adapter=best.name)),file=f)
    sys.exit(0)
dst=w/'merged'
assert not dst.exists()
count=flash_dit.merge(R/'models',best,dst,cfg['dit_scale'])
assert count>0 and (dst/'lm').exists() and (dst/'decoder').exists()
(dst/'ready.json').write_text(json.dumps(dict(file=best.name,strength=cfg['dit_scale'],layers=count)))
with (w/'logs/events.jsonl').open('a') as f:print(json.dumps(dict(completed='train',merged=count)),file=f)
