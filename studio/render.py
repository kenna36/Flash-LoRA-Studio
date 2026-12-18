import os,sys,json
from pathlib import Path
from types import SimpleNamespace
os.environ.setdefault('ACEMUSIC_AUDIO_VRAM_GIB','8.5')
os.environ.update(ACEMUSIC_LOW_VRAM='1',ACEMUSIC_ENCODER_BITS='0')
from acemusic import generate,lora
req=json.loads(Path(sys.argv[1]).read_text('utf8'))
song_title=req.pop('song_title','').strip()
save_mp3=req.pop('save_mp3',False)
postfilter=req.pop('hissyfilter',0)
dit=req.pop('dit','')
models=Path('models')
if dit and dit!='@lvw':
    assert Path(dit).name==dit and dit not in ('.','..')
    models=Path('projects')/dit/'merged'
    assert (models/'ready.json').is_file()
lm_base=req.pop('lm_base','flash')
if lm_base!='flash' or dit=='@lvw':
    import king
    model_view=king.assemble(lm_base,models,dit=='@lvw')
    models=Path(model_view.name)
    print('Using',lm_base,flush=True)
adapter=req.pop('adapter')
scale=req.pop('scale')
info=lora.configure(Path(adapter).resolve() if adapter and scale else None,scale,'flash')
req['sampling']={'music':{k:req.pop(k) for k in ('temperature','top_k','top_p','penalty','window')}}
# Cover: follow an existing ABC score instead of letting Flash write one
score=None
score_path=req.pop('score_file','')
if score_path:
    p=Path(score_path).resolve()
    allowed=[Path('studio/library').resolve(),Path('projects').resolve()]
    assert p.suffix=='.abc' and p.is_file() and any(a in p.parents for a in allowed),'Cover score must be an .abc file in studio/library or projects'
    score=p.read_text('utf8')
    print('Cover: following score',p.name,flush=True)
opts=generate.validate_options(dict(**req,music=True,fixed_window=True,streaming=False,score=score))
request=Path(sys.argv[1])
scheduled=request.name.startswith('sample-')
label=request.parents[1].name+' - '+request.stem[7:] if scheduled else ''
folder=Path('output/samples')/((request.parents[1].name+'-'+request.stem) if scheduled else 'studio-'+request.stem[-10:])
before=set(folder.glob('*/music.wav'))
if os.environ.get('FLASH_RESTORE'):
    key=os.environ['FLASH_RESTORE']
    restored=generate.Session.restore(folder.resolve(),key)
    assert restored.state['lm_complete'] and restored.options==opts and restored.status=='failed'
    generate.Session=lambda root,options:restored
def validated(_):return opts
generate.validate_options=validated
sys.argv=['generate','--models',str(models.resolve()),'--backend','pytorch','--lm-backend','transformers','--staged','--lm-device','cuda','--audio-device','cuda','--whole-song','--caption',opts['caption'],'--out',str(folder)]
generate.main()
for wav in set(folder.glob('*/music.wav'))-before:
    (wav.parent/'settings.json').write_text(json.dumps(dict(label=label,hissyfilter=postfilter,song_title=song_title,save_mp3=save_mp3,lm_base=lm_base,dit=dit,options=opts,adapter=info,backend='pytorch',lm_backend='transformers',lm_dtype='float16',staged=True),indent=2,ensure_ascii=False,default=str),'utf8')

    if scheduled:request.with_suffix('.done').write_text(str(wav.resolve()),'utf8')
