"""Prepare immutable training rows. Audio is cut only at reviewed lyric boundaries."""
import hashlib,importlib.util,json,math,re
from functools import lru_cache
from pathlib import Path
import soundfile as sf
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('studio_text_format',ROOT/'trainer-v4/backend/text_format.py')
fmt=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fmt)

@lru_cache(maxsize=2)
def tokenizer(kind):
    path=ROOT/'models'/('lm' if kind=='lm' else 'dit/tokenizer')/'tokenizer.json'
    if not path.is_file():raise ValueError('Missing Flash tokenizer. Run Setup.bat.')
    tok=Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    return tok

@lru_cache(maxsize=2048)
def count(kind,text):
    return len(tokenizer(kind).encode(text,add_special_tokens=False).ids)

def clean(text):
    return '\n'.join(' '.join(line.split()) for line in text.splitlines() if line.strip())

def normalized(row):
    lyrics=clean(row['lyrics'])
    caption=clean(row['caption'])
    vocal=clean(row.get('vocal_description',''))
    if vocal and lyrics!='[Instrumental]':caption=vocal.rstrip('.')+'. '+caption
    return dict(row,lyrics=lyrics,caption=caption)

def measure(row,trigger='',language='en'):
    frames=math.ceil(row['duration']*25)
    caption=(trigger.strip()+', ' if trigger.strip() else '')+row['caption']
    lyrics=row['lyrics']
    prompt,lyric=fmt.condition_texts(dict(row,language=row.get('language') or language),frames,row['caption'])
    user=f'# Caption\n{caption}\n\n# Lyric\n{lyrics}\n'
    tokens=count('lm',fmt.chat_prompt(caption,lyrics)+fmt.plan_text(row,frames)+'\n\n')
    return dict(chars=len(user),lm=tokens,sequence=tokens+frames+1,
                prompt=count('dit',prompt),lyric=count('dit',lyric))

def problems(m,lm,dit):
    issues=[]
    if lm and m['chars']>4096:issues.append(f"LM prompt {m['chars']}/4096 characters")
    if dit and m['prompt']>512:issues.append(f"DiT description {m['prompt']}/512 tokens")
    if dit and m['lyric']>2048:issues.append(f"DiT lyrics {m['lyric']}/2048 tokens")
    return issues

def reviewed(dataset,analysis,rows):
    """Match by recording identity. Never trust a position in a filtered collection."""
    result={}
    def read(path):return json.loads(path.read_text('utf8'))
    timeline=dataset/'timeline.json'
    if timeline.exists():
        for row,lines in zip(rows,read(timeline)):result[row['sha256']]=lines
    if (analysis/'review.json').exists() and (analysis/'songs.json').exists():
        for row,lines in zip(read(analysis/'songs.json'),read(analysis/'review.json')):
            result[row['sha256']]=lines
    return result

def partition(row,lines,fits):
    if not lines or not all(l.get('approved') is True for l in lines):return None
    # Keep section labels and all original words, even if the review reuses a section name.
    groups=[];pending=[];end=0
    for line in row['lyrics'].splitlines():
        pending.append(line)
        if re.fullmatch(r'(\[[^\]]+\]\s*)+',line):continue
        if len(groups)>=len(lines):return None
        ref=lines[len(groups)]
        a,b=ref['start'],ref['end']
        if not (end<=a<b<=row['duration']+.05) or clean(ref['text'])!=line:return None
        groups.append(('\n'.join(pending),a,b));pending=[];end=b
    if len(groups)!=len(lines) or len(groups)<2:return None
    if pending:groups[-1]=('\n'.join([groups[-1][0],*pending]),*groups[-1][1:])
    cuts=[0]+[(left[2]+right[1])/2 for left,right in zip(groups,groups[1:])]+[row['duration']]
    def segment(i,j):
        return dict(row,lyrics='\n'.join(x[0] for x in groups[i:j]),duration=cuts[j]-cuts[i],
                    clip_start=cuts[i],clip_end=cuts[j],source_sha256=row['sha256'])
    # Backtrack if taking the largest prefix would strand a very short final clip.
    n=len(groups);stack=[0];previous={0:None}
    while stack:
        i=stack.pop()
        if i==n:break
        for j in range(i+1,n+1):
            if cuts[j]-cuts[i]<10:continue
            if j<n and cuts[-1]-cuts[j]<10:continue
            if j in previous:continue
            if not fits(segment(i,j)):break
            previous[j]=i
            stack.append(j)
    if n not in previous:return None
    pieces=[]
    while n:
        i=previous[n];pieces.append(segment(i,n));n=i
    pieces.reverse()
    for i,p in enumerate(pieces,1):p['name']=f"{row['name']} - part {i} of {len(pieces)}"
    return pieces

def prepare(rows,lines,d,lm,dit):
    output=[];notes=[];errors=[]
    def stats(r):
        m=measure(r,d.trigger if lm else '',d.dit_language)
        if lm and d.lyrics_mode=='omit' and r['lyrics']!='[Instrumental]':
            vocal=measure(dict(r,lyrics='[Vocals] ...'),d.trigger,d.dit_language)
            m.update(chars=vocal['chars'],sequence=vocal['sequence'])
        return m
    def fits(r):
        m=stats(r)
        return not problems(m,lm,dit) and (not lm or m['sequence']+8<=d.limit)
    for source in rows:
        row=normalized(source)
        name=row['name']
        if lm and not dit and d.lyrics_mode=='omit' and row['lyrics']!='[Instrumental]':
            row['lyrics']='[Vocals] ...'
        m=stats(row)
        bad=problems(m,lm,dit)
        crop=lm and m['sequence']+8>d.limit
        if not bad and not crop:
            output.append(row)
            continue
        if dit and m['prompt']>512:
            errors.append(f"{name} · DiT description {m['prompt']}/512 tokens. Shorten the description or vocal notes.")
            continue
        parts=partition(row,lines.get(row['sha256']),fits) if row['lyrics']!='[Instrumental]' else None
        if parts:
            output.extend(parts)
            notes.append(f"{name} · {len(parts)} aligned clips, same dataset split")
            continue
        if bad:
            fallback=dict(row,lyrics='[Vocals] ...')
            if d.omit_oversize and row['lyrics']!='[Instrumental]' and not problems(stats(fallback),lm,dit):
                output.append(fallback)
                notes.append(f'{name} · lyrics omitted for this recording only')
            else:
                errors.append(f"{name} · {', '.join(bad)}. Shorten text, approve matching non-overlapping lines in Analyzer or enable oversized lyric omission.")
            continue
        output.append(row)
        if row['lyrics']!='[Instrumental]':
            notes.append(f"{name} · about {m['sequence']} LM tokens / {d.limit}. Unaligned LM excerpts omit lyrics.")
    if errors:raise ValueError('\n'.join(errors))
    return output,notes

def materialize(rows,folder):
    result=[]
    verified=set()
    for i,item in enumerate(rows):
        if 'clip_start' not in item:
            result.append(item);continue
        if item['path'] not in verified:
            with Path(item['path']).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=item['source_sha256']:
                    raise ValueError('Recording changed after import. Reimport and review its timing before splitting.')
            verified.add(item['path'])
        folder.mkdir(exist_ok=True,parents=True)
        dst=folder/f'clip-{i:04d}.wav'
        with sf.SoundFile(item['path']) as source:
            sr=source.samplerate
            a=round(item['clip_start']*sr)
            b=min(len(source),round(item['clip_end']*sr))
            if b-a<10*sr-1:raise ValueError('Source audio duration changed. Check the dataset.')
            source.seek(a)
            with sf.SoundFile(dst,'w',sr,source.channels,subtype='FLOAT') as out:
                for block in source.blocks(frames=b-a,blocksize=65536,dtype='float32'):out.write(block)
        with dst.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        result.append(dict(item,path=str(dst.resolve()),sha256=digest,duration=(b-a)/sr))
    if len({s['sha256'] for s in result})!=len(result):raise ValueError('Duplicate audio clips found. Check the dataset before training.')
    return result
