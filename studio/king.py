"""Optional no-ABC King LM checkpoints. Share the installed Flash runtime and DiT."""
from pathlib import Path
import os,tempfile
ROOT=Path(__file__).resolve().parents[1]
PINS={
 'king-balance':('877ee9be0a0e734f426af04c012942f57e3fcbbf',3896914424,'0cd1714d0faee9cbfa2184f27de17abdead38557e89ad9b6884202d81749d3f0'),
 'king-diverse':('5c1aceb2588152fd581c7f18eac8002a532b062e',3896914448,'41ff2192649d1180a7b50f603dadb9ea3bd93d454b771e57b50e9bae222317f8')
}

def weights(key):
    return ROOT/'models/variants'/key/PINS[key][0]/'model.safetensors'

def ready(key):
    try:return key in PINS and weights(key).stat().st_size==PINS[key][1]
    except OSError:return False

def install(key,fetch):
    rev,_,digest=PINS[key]
    url=f'https://huggingface.co/longyu1315/{key}-preview/resolve/{rev}/lm/model.safetensors'
    fetch(key,weights(key),url,digest)

def assemble(key,base,lvw=False):
    import variants
    if lvw and not variants.ready('lvw'):raise RuntimeError('Install LvW in Settings first.')
    if key!='flash' and not ready(key):raise RuntimeError('Install the selected King model in Settings first.')
    work=tempfile.TemporaryDirectory(prefix='king-',dir=ROOT/'logs')
    root=Path(work.name)
    try:
        for part in ('lm','dit','decoder'):
            folder=ROOT/'models/lm' if part=='lm' else base/part
            for src in folder.rglob('*'):
                rel=src.relative_to(folder)
                if '.cache' in rel.parts or not src.is_file():continue
                dst=root/part/rel
                dst.parent.mkdir(parents=True,exist_ok=True)
                if part=='lm' and key!='flash' and rel.as_posix()=='model.safetensors':src=weights(key)
                if part=='dit' and lvw and rel.as_posix()=='weights.safetensors':src=variants.location('lvw')/rel
                os.link(src,dst)
        return work
    except OSError as exc:
        work.cleanup()
        raise RuntimeError('Alternate models require hard links on the same local volume as Studio.') from exc
