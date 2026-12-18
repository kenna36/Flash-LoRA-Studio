"""Pinned optional ACE Music model downloads and isolated inference."""
from pathlib import Path
import hashlib,sys,os
ROOT=Path(__file__).resolve().parents[1]
PINS={
  "hissyfilter": {
    "folder": "hissyfilter",
    "repo": "mcnameface/ACE-Music-v1-Flash-hissyfilter",
    "revision": "514702c059ac71b1518a768dda3e0cf0bf7fe771",
    "files": {
      "NOTICE": [
        145,
        "5a3168bd6b1ed1c87aba00582de8de44fecbbd36c5964f89534686b575c50809"
      ],
      "LICENSE": [
        11357,
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
      ],
      "LICENSE-ACE-Music-v1-Flash": [
        14145,
        "a1a67b8bb86ac2b13a203a5029acf119c79b72f6e7c8715d848d5fe1316a4f16"
      ],
      "hissyfilter/__init__.py": [
        933,
        "10d2e69f6a44c33efcd02e6c4ab8c7c7be792300d01f8b3912ab1102f6ea5927"
      ],
      "hissyfilter/model.py": [
        5571,
        "254a80fd91aa8d45502dcef56589277b4a2f515d6c06a7103e9809a0ad344e78"
      ],
      "hissyfilter.safetensors": [
        952200,
        "74f58da31229bf72b22a19006f5ce66076ae7c3e74aabccc6726f52b1a1ec1ee"
      ]
    }
  },
  "ms2": {
    "folder": "ms2_latent_encoder",
    "repo": "mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder",
    "revision": "5e03a95288047135273a99d13d5a33166d8d32f8",
    "files": {
      "NOTICE": [
        145,
        "5a3168bd6b1ed1c87aba00582de8de44fecbbd36c5964f89534686b575c50809"
      ],
      "LICENSE": [
        11357,
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
      ],
      "LICENSE-ACE-Music-v1-Flash": [
        14145,
        "a1a67b8bb86ac2b13a203a5029acf119c79b72f6e7c8715d848d5fe1316a4f16"
      ],
      "ms2_latent_encoder/__init__.py": [
        1117,
        "c2d2b21c9e49f8d2299375eb51eef3e887537ca0c749fc9c371a43d7ca1ca792"
      ],
      "ms2_latent_encoder/model.py": [
        8627,
        "770a8ac6259bed4a822cd38ad4b649240c584d0395106c54d78fd632305e2352"
      ],
      "ms2_latent_encoder.safetensors": [
        163512480,
        "24715a118e6179ac0cab85a953ea93108e142b6154a09f37158f3c6d0505a200"
      ],
      "ms2_latent_encoder/decoder.py": [
        6949,
        "73cdd0a00853449b303fae3d90a7c8f90679b14621a36172735cd72094f88c57"
      ],
      "ms2_latent_encoder/flash_decoder_model.py": [
        12710,
        "ce475787adb2967a5160d6fa44f11602094fd58322f3960b3b0bdb8168c6c727"
      ],
      "ms2_latent_encoder/flash_decoder_model.LICENSE.txt": [
        11249,
        "1f0392902b1c1500ccaf1698b52e19d67c6cc42e2789f17cfb201ca8f72da24c"
      ]
    }
  }
}

def installed(key):
    pin=PINS[key]
    folder=ROOT/'models'/pin['folder']
    try:
        return all((folder/n).stat().st_size==size for n,(size,_) in pin['files'].items())
    except OSError:return False

def download(key,fetch):
    pin=PINS[key]
    for n,(_,digest) in pin['files'].items():
        print('Checking',n,flush=True)
        fetch(n,'models/'+pin['folder']+'/'+n,'https://huggingface.co/'+pin['repo']+'/resolve/'+pin['revision']+'/'+n,digest)

def load(key,device):
    import torch,importlib
    pin=PINS[key]
    folder=ROOT/'models'/pin['folder']
    runtime=folder/'runtime'/pin['revision']
    for n,(_,digest) in pin['files'].items():
        buf=(folder/n).read_bytes()
        if hashlib.sha256(buf).hexdigest()!=digest:raise ValueError('Unexpected checksum for '+n)
        if not n.endswith('.py'):continue
        # Keep upstream files untouched. Run convolutions in FP32 on pre-Ampere CUDA.
        text=buf.decode('utf8')
        for condition in ['x.is_cuda','z.is_cuda',"S.device.type == 'cuda'"]:
            text=text.replace('enabled='+condition+')','enabled='+condition+' and torch.cuda.get_device_capability()[0]>=8)')
        dst=runtime/n
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_text('# Modified by Studio for pre-Ampere CUDA support.\n'+text,'utf8')
    sys.path.insert(0,str(runtime))
    mod=importlib.import_module(pin['folder'])
    args=[str(folder/(pin['folder']+'.safetensors'))]
    if key=='ms2':args.append(str(ROOT/'models/decoder'))
    return mod.load(*args,device=device)

def filter_audio(src,dest,strength,model=None,device='cuda'):
    import torch,soundfile as sf
    if not 0<strength<=1.5:raise ValueError('Choose a strength between 0 and 1.5')
    audio,sr=sf.read(src,dtype='float32',always_2d=True)
    if sr!=48000 or audio.shape[1]!=2:raise ValueError('Expected 48 kHz stereo Flash audio')
    if model is None:model=load('hissyfilter',device)
    with torch.inference_mode():
        x=torch.from_numpy(audio.T.copy()).to(device)
        # Count completed filter windows without changing the model's overlap or arithmetic.
        import math
        marker=Path(dest).with_suffix('.progress')
        count=max(1,math.ceil((x.shape[-1]-2*sr)/(3*sr)))
        original=model.filter_audio
        completed=0
        def report(*args,**kwargs):
            nonlocal completed
            result=original(*args,**kwargs)
            completed+=1
            if device=='cuda':torch.cuda.synchronize()
            marker.write_text(f'{completed} {count}')
            return result
        model.filter_audio=report
        try:y=model.apply(x,strength=strength,chunk_s=5)
        finally:model.filter_audio=original
        if y.shape!=x.shape or not torch.isfinite(y).all():raise ValueError('Invalid audio')
        peak=y.abs().max().item()
        if not peak:raise ValueError('Silent output')
        y=y*min(1.,.98/peak)
        dest=Path(dest)
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.partial.wav')
        sf.write(tmp,y.cpu().numpy().T,sr,subtype='PCM_24')
        os.replace(tmp,dest)
        print('Filtered',src,'strength',strength,'peak before limiter',round(peak,4),flush=True)

if __name__=='__main__':
    import torch
    torch.set_num_threads(4)
    filter_audio(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]))
