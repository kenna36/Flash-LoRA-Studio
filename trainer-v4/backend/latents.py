# Adapted for Flash LoRA Studio from Lucere AFV1 Trainer 5c7dc1c. See ../NOTICE.
"""Real audio -> the latent Flash's DiT paints (25 frames per second, 128 channels). Only DiT training needs it.

Flash's own audio encoder was not released. AceSpecEncoder V2 is a community encoder trained to give, for a
recording, the latent Flash's decoder would turn back into that recording. Its code is one Python file, downloaded
with its weights at a pinned revision and loaded from that file by path.
"""
import hashlib, importlib.util, os, sys
from pathlib import Path

import numpy as np

from .paths import ENCODER, LATENT_CACHE
from .tokens import load_audio


def load_encoder(device='cuda'):
    file = ENCODER['folder'] / ENCODER['code']
    spec = importlib.util.spec_from_file_location('lucere_ace_spec_encoder', file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.AceSpecEncoderV2.from_pretrained(str(ENCODER['folder'] / ENCODER['weights']), device=device)


def _cache_file(path,revision=None):
    p = Path(path); st = p.stat()
    key = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}|{revision or ENCODER['revision']}"
    return LATENT_CACHE / (hashlib.sha1(key.encode('utf-8')).hexdigest() + '.npy')


def cached(path,revision=None):
    f = _cache_file(path,revision)
    return f if f.is_file() else None


def song_latent(encoder, path,revision=None):
    """The latent of a whole song, [frames, 128], float16 on disk. Cached per file."""
    f = _cache_file(path,revision)
    if f.is_file():
        return np.load(f)
    wave = load_audio(path)
    wave = wave[:2] if wave.shape[0] >= 2 else wave.repeat(2, 1)          # the encoder reads stereo
    z = encoder.encode_track(wave, spec_decoder=None, device=next(encoder.parameters()).device).numpy()
    if not np.isfinite(z).all():
        raise ValueError('the encoder returned values that are not numbers')
    LATENT_CACHE.mkdir(parents=True, exist_ok=True)
    part = f.with_name(f'{f.stem}.{os.getpid()}.part.npy')       # whole before it has its name: another training may be reading
    np.save(part, z.astype(np.float16))
    os.replace(part, f)
    return z.astype(np.float16)


def ms2_latent(encoder,path,revision):
    import torch
    p=Path(path)
    st=p.stat()
    key=f'{p.resolve()}|{st.st_size}|{st.st_mtime_ns}|{revision}|{torch.cuda.get_device_capability()[0]>=8}'
    f=LATENT_CACHE/'ms2'/(hashlib.sha256(key.encode()).hexdigest()+'.npy')
    if f.is_file():return np.load(f,allow_pickle=False)
    wave=load_audio(p)
    wave=wave[:2] if wave.shape[0]>=2 else wave.repeat(2,1)
    z=encoder.encode(wave.to('cuda')).cpu().numpy().astype(np.float16)
    if z.shape!=((wave.shape[1]+1919)//1920,128) or not np.isfinite(z).all():
        raise ValueError('MS2 returned invalid latents')
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix(f'.{os.getpid()}.part.npy')
    np.save(tmp,z)
    os.replace(tmp,f)
    return z


def aligned(z, codes, head):
    """The stretch of a song's latent that goes with its tokens.

    tokens.song_tokens drops a long silence at the start (all but 5 frames of it, when it is over 50 frames) and
    cuts the end; the same frames are taken here, so that frame i of the latent is the sound of token i.
    """
    start = head - 5 if head > 50 else 0
    return z[start:start + len(codes)]
