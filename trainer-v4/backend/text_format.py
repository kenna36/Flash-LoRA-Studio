"""Shared Flash prompt formatting for training and CPU-only validation."""
import math,re,yaml

SYSTEM_PROMPT = '# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n'
REFERENCE = '\n\n# Reference\nnone\nuse_abc: '      # true when a score comes between the plan and the music
INSTRUCTION = 'Generate audio semantic tokens based on the given conditions:'
TEXT_LIMITS = dict(prompt=512, lyric=2048)          # the most the engine reads of each text, in text tokens

def _instrumental(lyrics):
    for line in str(lyrics or '').splitlines():
        s = line.strip()
        if not s or re.fullmatch(r'\[\s*\*\s*\]', s) or re.fullmatch(r'(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+', s):
            continue
        return False
    return True


def user_prompt(caption, lyrics):
    """The user message as the engine writes it. An empty caption leaves the caption block out (unconditioned on style)."""
    lyrics = '\n'.join(line.strip() for line in str(lyrics or '').replace('\r\n', '\n').replace('\r', '\n').splitlines())
    if _instrumental(lyrics):
        lyrics = '[Instrumental]'
    head = f'# Caption\n{caption.strip()}\n\n' if caption and caption.strip() else ''
    return (head + f'# Lyric\n{lyrics}\n')[:4096]


def chat_prompt(caption, lyrics, score=False):
    return (f'<|im_start|>system\n{SYSTEM_PROMPT.rstrip()}<|im_end|>\n'
            f'<|im_start|>user\n{user_prompt(caption, lyrics)}{REFERENCE}{str(bool(score)).lower()}<|im_end|>\n'
            '<|im_start|>assistant\n')


def plan_text(song, frames, with_caption=True):
    """The plan the model writes before the music: tempo, description, length, key, language, meter."""
    d = {}
    if song.get('bpm'):
        d['bpm'] = int(round(float(song['bpm'])))
    if with_caption and song.get('caption'):
        d['caption'] = song['caption'].strip()
    d['duration'] = int(round(frames / 25))
    if song.get('keyscale'):
        d['keyscale'] = str(song['keyscale'])
    if song.get('language'):
        d['language'] = str(song['language'])
    t = str(song.get('timesignature') or '').strip()
    if t:
        d['timesignature'] = int(t) if t.isdigit() else t
    return '<think>\n' + yaml.dump(d, sort_keys=True, allow_unicode=True) + '</think>'


def _meta(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 'N/A'
    text = str(value).strip()
    return 'N/A' if text in ('', '-1', 'None', 'none', 'null', 'N/A') else text


def condition_texts(song, frames, caption):
    """(caption text, lyrics text) as the engine writes them for the DiT's two text towers.

    The first carries the description with tempo, meter, key and length; the second the language and the lyrics.
    A song without sung words is given the language "zxx", as in the model's own training; one with words and
    no language given is taken as English.
    """
    meter = _meta(song.get('timesignature'))
    if meter != 'N/A':
        meter = meter.replace('time signature', '').strip() or 'N/A'
    bpm = song.get('bpm')
    try:
        bpm = int(round(float(bpm))) if bpm not in (None, '') else None
    except (TypeError, ValueError):
        bpm = None
    metas = (f'- bpm: {_meta(bpm)}\n- timesignature: {meter}\n- keyscale: {_meta(song.get("keyscale"))}\n'
             f'- duration: {math.ceil(frames / 25)} seconds\n')
    lyrics = '\n'.join(line.strip() for line in str(song.get('lyrics') or '').replace('\r\n', '\n').replace('\r', '\n').splitlines())
    if re.sub(r'\[[^\]]*\]', ' ', lyrics).strip():
        language = re.split(r'[\s,;]+', str(song.get('language') or '').strip())[0]
        if language in ('', 'unknown', 'und', 'zxx', 'None', 'none', 'null', 'N/A'):
            language = 'en'          # the engine would guess it from the words; a dataset should say it
    else:
        lyrics, language = lyrics.strip() or '[Instrumental]', 'zxx'
    return (f'# Instruction\n{INSTRUCTION}\n\n# Caption\n{caption}\n\n# Metas\n{metas}<|endoftext|>\n',
            f'# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n')
