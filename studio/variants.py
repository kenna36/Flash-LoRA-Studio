from pathlib import Path
import hashlib,sys,os
ROOT=Path(__file__).resolve().parents[1]
PINS={
  "luni": {
    "spec_refiner_universal.py": [
      "https://raw.githubusercontent.com/LumiWasTaken/ACE-Music-V1-Flash/73122164f13e604d26b23786e56cd75ad4600e66/acemusic/studio/spec_refiner_universal.py",
      34775,
      "07cb6134d64a0a3fdd50ccaf243db928ccd32f42e10bd9375be9c833d14982e4"
    ],
    "refiner/stft.py": [
      "https://raw.githubusercontent.com/LumiWasTaken/ACE-Music-V1-Flash/73122164f13e604d26b23786e56cd75ad4600e66/acemusic/studio/refiner/stft.py",
      5483,
      "438d645fc40fe278512849d6c74054d47c79f9338169c7eaf51043951689b704"
    ],
    "refiner_config.json": [
      "https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/95743a8baa81557574e958f095f8f348ab63c981/refiner_config.json",
      1009,
      "2858c29b2e613b7701280c397e0766ad030d04dbfdcfa80232973080f833df57"
    ],
    "NOTICE": [
      "https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/95743a8baa81557574e958f095f8f348ab63c981/NOTICE",
      145,
      "5a3168bd6b1ed1c87aba00582de8de44fecbbd36c5964f89534686b575c50809"
    ],
    "LICENSE": [
      "https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/95743a8baa81557574e958f095f8f348ab63c981/LICENSE",
      14145,
      "a1a67b8bb86ac2b13a203a5029acf119c79b72f6e7c8715d848d5fe1316a4f16"
    ],
    "ace_spec_encoder_v2.py": [
      "https://raw.githubusercontent.com/LumiWasTaken/ACE-Music-V1-Flash/73122164f13e604d26b23786e56cd75ad4600e66/acemusic/studio/ace_spec_encoder_v2.py",
      33894,
      "dcca98c6ac7b24aed96b3a35c8b3a765a2a438fa917008d7f7fa2bd074ab3d51"
    ],
    "spec_encoder_config.json": [
      "https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/95743a8baa81557574e958f095f8f348ab63c981/spec_encoder_config.json",
      283,
      "80b113a43dd146c5aea19cd61837669beb296602f09a03e762830989e012cbc0"
    ],
    "spec_refiner_4096.safetensors": [
      "https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/95743a8baa81557574e958f095f8f348ab63c981/spec_refiner_4096.safetensors",
      94004292,
      "40279f7747e6037d894261d058ddfe7314dabbde32d478136a99074050922e9a"
    ],
    "spec_encoder_4096.safetensors": [
      "https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/95743a8baa81557574e958f095f8f348ab63c981/spec_encoder_4096.safetensors",
      168874000,
      "7897d878a3578953b30ea0123011349cbf35e032319d023844748aff09dd41bf"
    ]
  },
  "lvw": {
    "weights.safetensors": [
      "https://huggingface.co/Lucasgitguy-co/LvW-Music-f4/resolve/a6101e240a670d9f6a8217dcdbd7a3273d1e98fb/dit/weights.safetensors",
      5875962512,
      "e93861113ef57ae3764208bc88094015a4622d09411a476b1e1fb327deea0958"
    ]
  }
}

def location(key):
    return ROOT/'models/variants'/key

def ready(key):
    try:return all((location(key)/name).stat().st_size==size for name,(_,size,_) in PINS[key].items())
    except OSError:return False

def install(key,fetch):
    for name,(url,_,digest) in PINS[key].items():
        fetch(key+' '+name,location(key)/name,url,digest)

def load_luni():
    if not ready('luni'):raise RuntimeError('Install Luni in Settings first.')
    for name,(_,_,digest) in PINS['luni'].items():
        if name.endswith('.py') and hashlib.sha256((location('luni')/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Luni source checksum mismatch')
    import types
    package=types.ModuleType('_studio_luni')
    package.__path__=[str(location('luni'))]
    sys.modules[package.__name__]=package

def refine(src,dst):
    import torch,soundfile as sf
    load_luni()
    from _studio_luni.spec_refiner_universal import SpecRefinerUniversal4096
    x,sr=sf.read(src,dtype='float32',always_2d=True)
    if sr!=48000 or x.shape[1]!=2:raise ValueError('Expected stereo 48 kHz WAV')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=SpecRefinerUniversal4096.from_export(location('luni'),device=device)
    with torch.inference_mode():
        audio=torch.from_numpy(x.T.copy()).to(device)
        forward=model.forward
        count=(audio.shape[-1]+479)//480
        total=1 if count<=256 else (count+127)//128
        completed=0
        def report(*args,**kwargs):
            nonlocal completed
            result=forward(*args,**kwargs)
            completed+=1
            if device=='cuda':torch.cuda.synchronize()
            dst.with_suffix('.progress').write_text(f'{completed} {total}')
            return result
        model.forward=report
        y=model.refine_waveform(audio,chunk_stft_frames=256)
        if y.shape!=audio.shape or not torch.isfinite(y).all() or not y.abs().max():raise ValueError('Invalid refined audio')
        y=y*min(1.,.98/y.abs().max().item())
        tmp=dst.with_suffix('.partial.wav')
        sf.write(tmp,y.cpu().numpy().T,sr,subtype='PCM_24')
        os.replace(tmp,dst)
        print('Luni refined',dst,flush=True)

if __name__=='__main__':
    import torch
    torch.set_num_threads(4)
    refine(Path(sys.argv[1]),Path(sys.argv[2]))
