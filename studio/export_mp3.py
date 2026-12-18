"""Encode generated stereo WAVs with Studio's pinned SoundFile runtime."""
import sys
from pathlib import Path
import soundfile as sf

def encode(src):
    dst=src.with_suffix('.mp3')
    tmp=dst.with_suffix('.part.mp3')
    try:
        with sf.SoundFile(src) as wav, sf.SoundFile(tmp,'w',wav.samplerate,wav.channels,
                compression_level=0,bitrate_mode='CONSTANT') as out:
            for block in wav.blocks(blocksize=65536,dtype='float32'):
                out.write(block)
        tmp.replace(dst)
        print('Saved MP3',dst,flush=True)
    finally:
        tmp.unlink(missing_ok=True)

if __name__=='__main__':
    for arg in sys.argv[1:]:
        encode(Path(arg))
