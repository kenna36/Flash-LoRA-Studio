"""Report measured Flash events and estimate the unreported work from local timings."""
import json, time, statistics
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=ROOT/'output/samples'

def events(path):
    with path.open('rb') as f:
        for line in f:
            if not line.endswith(b'\n'):continue
            try:yield json.loads(line)
            except (ValueError,UnicodeError):continue

@lru_cache(maxsize=32)
def history(path,stamp):
    by_kind={e.get('event'):e for e in events(path)}
    if by_kind.get('status',{}).get('status')!='complete':return
    dit=by_kind.get('dit',{})
    music=by_kind.get('stage_end',{})
    if not dit.get('frames') or not music.get('seconds') or 'decoder' not in by_kind:return
    frames=dit['frames']
    return (frames/music['seconds'],max(0,music['elapsed']-music['seconds']),
            max(0,dit['elapsed']-music['elapsed']-dit['seconds']),
            dit['seconds']/frames/max(1,dit.get('nfe',dit['steps'])),by_kind['decoder']['seconds']/frames)

def timings():
    files=sorted(SAMPLES.glob('*/*/settings.json'),key=lambda p:p.stat().st_mtime,reverse=True)
    stats=[]
    for f in files[:16]:
        try:
            item=history(f.with_name('events.jsonl'),f.stat().st_mtime_ns)
            if item:stats.append(item)
        except (OSError,ValueError,KeyError,TypeError,ZeroDivisionError):continue
        if len(stats)>=8:break
    return [statistics.median(v) for v in zip(*stats)] if stats else None

def estimate(req,started,now,rows,baseline,exit_code=None,filter_start=None):
    total=round(req['duration']*25)
    elapsed=max(0,now-started)
    steps=req.get('steps',16)
    nfe=steps*2 if req.get('sampler')=='midpoint' else steps+int(req.get('sampler')=='ab3')
    filtering=bool(req.get('hissyfilter'))
    current=0
    phase=0
    speed=None
    since=0
    for e in rows:
        kind=e.get('event')
        if kind=='lm_progress' and e.get('stage')=='music':
            if e.get('tokens',0)>10 and e.get('seconds',0)>0:speed=e['tokens']/e['seconds']
            if not phase:phase=1;since=e['elapsed']
        elif kind=='generation_progress' and e.get('stage')=='music':
            current=e['current'];total=e['total'] or total
            if not phase:phase=1;since=e['elapsed']
        elif kind=='stage_handoff' and e.get('stage')=='audio':phase=2;since=e['elapsed']
        elif kind=='dit':phase=3;since=e['elapsed']
        elif kind=='decoder':phase=4;since=e['elapsed']
    if filter_start:phase=4
    local_elapsed=max(0,elapsed-since)
    eta=None
    music_eta=None
    if phase==1 and speed:music_eta=max(0,(total-current)/speed)
    if baseline:
        rate,prep,load,dit,decode=baseline
        costs=[prep,total/max(.01,speed or rate),load+dit*total*nfe,decode*total,2.]
        remaining=max(0,costs[phase]-local_elapsed)
        if music_eta is not None:remaining=music_eta
        eta=remaining+sum(costs[phase+1:])
        if eta<1:eta=None
    fraction=current/max(1,total)
    progress=(elapsed/(elapsed+eta)*100 if eta is not None else
              ([0,10+55*fraction,65,87,95][phase]))
    if baseline and eta is None:progress=[8,64,88,96,99][phase]
    if filtering and phase<4:progress*=.93
    if filtering and phase==4:
        progress=93
        eta=None
    return dict(phase=phase,seconds=round(elapsed),eta=round(eta) if eta else None,
                music_eta=round(music_eta) if music_eta else None,rate=round(speed,1) if speed else None,
                percent=100 if exit_code==0 else min(99,round(progress)),total=total,current=current,
                duration=req['duration'],steps=steps,filtering=filtering,finished=exit_code==0,
                failed=exit_code not in (0,None),calibrated=bool(baseline),filter_running=bool(filter_start))

def filter_stats(dest,started,now,code,standalone=False):
    stats=dest.with_suffix('.progress')
    n=0
    count=0
    if stats.is_file() and stats.stat().st_mtime>=started-1:
        try:n,count=map(int,stats.read_text().split())
        except (ValueError,OSError):pass
    elapsed=max(0,now-started)
    ratio=n/max(1,count)
    eta=round(elapsed*(count-n)/n) if 0<n<count else None
    return dict(phase=4,filtering=True,filter_running=True,standalone=standalone,seconds=round(elapsed),
                chunks=n,chunk_count=count,eta=eta or None,percent=100 if code==0 else min(99,round(100*ratio if standalone else 93+7*ratio)),
                finished=code==0,failed=code not in (0,None),calibrated=bool(count))

def report(path,started,code,action='Generating',name=''):
    if code is None:return snapshot(path,started,code,action,name)
    return completed(path,started,code,action,name)

@lru_cache(maxsize=4)
def completed(*args):return snapshot(*args)

def snapshot(path,started,code,action='Generating',name=''):
    if not path:return None
    try:
        now=time.time() if code is None else max(started,(ROOT/'logs/studio.txt').stat().st_mtime)
        if action=='Filtering':
            return filter_stats(path.with_name('luni.wav' if name=='luni' else 'hissy-'+name+'.wav'),started,now,code,True)
        req=json.loads(path.read_text('utf8'))
        folder=SAMPLES/('studio-'+path.stem[-10:])
        log=next(folder.glob('*/events.jsonl'),None)
        rows=events(log) if log else ()
        clock=max(started,getattr(log.stat(),'st_birthtime',started)) if log else started
        marker=path.with_suffix('.filtering')
        filtering=marker.stat().st_mtime if marker.exists() else None
        if filtering and log:
            dest=log.with_name('luni.wav' if req['hissyfilter']=='luni' else 'hissy-'+str(req['hissyfilter'])+'.wav')
            result=filter_stats(dest,filtering,now,code)
        else:
            result=estimate(req,clock,now,rows,timings(),code,filtering)
        result['seconds']=max(0,round(now-started))
        result['id']=path.stem[-10:]
        return result
    except (ValueError,KeyError,TypeError,OSError,ArithmeticError):return None
