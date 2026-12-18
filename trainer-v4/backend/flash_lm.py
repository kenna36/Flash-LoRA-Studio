# Adapted for Flash LoRA Studio from Lucere AFV1 Trainer 5c7dc1c. See ../NOTICE.
"""ACE Music V1 Flash's language model, loaded for training without the official engine.

The released checkpoint is a 24-layer Qwen3.5 text tower run as a loop: the first layers once, the
middle layers several times (twice in the release), the last layers once. At the start of every pass
through the middle the hidden state is rewritten by a small learned "injection" (lm/loop/weights.safetensors).
This file rebuilds exactly that with stock Transformers, following the construction of the official
runtime (acemusic/backend/pytorch/lm_transformers.py), so that a LoRA trained here fits the model the
engine runs.

It also holds the prompt format the model was trained with (system text, "# Caption / # Lyric /
# Reference" user message, a YAML plan inside <think>, then the music tokens <|NNNNN|>).
"""
import json, math, re
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from .text_format import SYSTEM_PROMPT, REFERENCE, _instrumental, user_prompt, chat_prompt, plan_text
MUSIC_VOCAB = 32768
CONTEXT = 24576
REQUIRED = ('lm/model.safetensors', 'lm/config.json', 'lm/tokenizer.json', 'lm/loop/weights.safetensors')


def check_model_dir(folder):
    """Problems that stop training with this Flash folder; an empty list means it is usable."""
    folder = Path(folder)
    if not folder.is_dir():
        return ['The folder does not exist']
    problems = [f'Missing {name}' for name in REQUIRED if not (folder / name).is_file()]
    for part in ('dit', 'decoder'):
        if not (folder / part).is_dir():
            problems.append(f'Missing folder {part} (only needed to build the final model with the LoRA)')
    return problems


# ---------------------------------------------------------------- prompt
def score_block(score):
    """The score as it stands between the plan and the music (acemusic/lm/stages.py): (its opening, what the model writes)."""
    return '\n<abc>\n', score + '\n</abc>'


def music_token_range(tokenizer):
    first, last = tokenizer.convert_tokens_to_ids('<|00000|>'), tokenizer.convert_tokens_to_ids('<|32767|>')
    if first is None or last is None or last - first + 1 != MUSIC_VOCAB:
        raise ValueError('The tokenizer in this folder does not have Flash\'s 32,768 music tokens')
    return int(first)


# ---------------------------------------------------------------- model
class LoopInjection(nn.Module):
    """What rewrites the hidden state at the start of each pass through the middle layers."""

    def __init__(self, directory, width, dtype):
        super().__init__()
        from safetensors.torch import load_file
        directory = Path(directory)
        cfg = json.loads((directory / 'config.json').read_text(encoding='utf-8')) if (directory / 'config.json').is_file() else {}
        self.ortho_eps = float(cfg['ortho_eps']) if cfg.get('injection') == 'orthoinj' else None
        saved = load_file(str(directory / 'weights.safetensors'))
        projection, log_a, dt_bias = saved['projection.weight'], saved['log_a'], saved['dt_bias']
        if projection.shape != (width, width):
            raise ValueError('The loop weights do not match this model')
        step = torch.nn.functional.softplus(dt_bias.float())
        self.register_buffer('projection', projection.to(dtype).contiguous())
        self.register_buffer('scale', step.to(dtype))
        self.register_buffer('decay', torch.exp(-step * log_a.float().exp()).to(dtype))
        table = directory / 'initial_state.safetensors'
        if table.is_file():
            initial = load_file(str(table))['initial_state']
        else:   # the release ships no table: the runtime builds it from this fixed seed
            initial = torch.randn(CONTEXT, width, generator=torch.Generator(device='cpu').manual_seed(42)) / math.sqrt(width)
        self.register_buffer('initial_state', initial.to(dtype).contiguous())
        self.write = None

    def inject(self, state):
        kept = state * self.decay
        if self.ortho_eps is not None:      # drop the part of the kept state that lies along the first write
            value, anchor = kept.float(), self.write.float()
            amount = (value * anchor).sum(-1, keepdim=True) / (anchor.square().sum(-1, keepdim=True) + self.ortho_eps)
            kept = (value - amount * anchor).to(kept.dtype)
        return kept + self.write


class Boundary(nn.Module):
    """The first middle layer of a pass, preceded by the injection. `layer` is the transformer layer itself."""

    def __init__(self, layer, loop, first):
        super().__init__()
        self.layer, self.loop, self.first = layer, loop, first

    def forward(self, hidden_states, *args, **kwargs):
        loop = self.loop
        if self.first:
            loop.write = (hidden_states @ loop.projection.T) * loop.scale
            ids = kwargs.get('position_ids')
            start = int(ids[0, 0]) if ids is not None else 0
            state = loop.initial_state[start:start + hidden_states.shape[1]].to(hidden_states.dtype)
        else:
            if loop.write is None:
                raise RuntimeError('Second loop pass reached without the first')
            state = hidden_states
        return self.layer(loop.inject(state), *args, **kwargs)


def visits(lm_dir, depth=None):
    """The physical layer behind each layer the model runs, in order (24 stored layers become 32 visits).

    depth: how many times the middle layers run; left out, what the model folder says (2 in the release).
    """
    path = Path(lm_dir) / 'loop/config.json'
    cfg = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    a, b, c = cfg.get('layout', [8, 8, 8]); depth = int(depth or cfg.get('depth', 2))
    prefix, core, suffix = range(0, a), range(a, a + b), range(a + b, a + b + c)
    return (*prefix, *(tuple(core) * depth), *suffix), core[0]


def use_light_attention(model):
    """For training: attention whose memory grows with the song's length and not with its square.

    Several queries share each key and value in this model. Where PyTorch has no flash attention (its Windows
    builds), the only calculation it has for that layout writes down the whole length x length table, over 2 GB for a
    layer at 8,500 tokens. With the shared keys and values repeated, its memory-efficient one can be used instead. It is
    run in full precision, as the other does inside. Where flash attention exists nothing changes.
    """
    if torch.backends.cuda.is_flash_attention_available():
        return
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
        if attention_mask is not None:
            return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                          is_causal=is_causal, **kwargs)
        shared = query.shape[1] // key.shape[1]
        with torch.autocast(query.device.type, enabled=False):
            out = nn.functional.scaled_dot_product_attention(
                query.float(), key.float().repeat_interleave(shared, dim=1), value.float().repeat_interleave(shared, dim=1),
                dropout_p=dropout, scale=scaling, is_causal=query.shape[2] > 1 and (module.is_causal if is_causal is None else is_causal))
        return out.to(value.dtype).transpose(1, 2).contiguous(), None

    AttentionInterface.register('lucere_light', attention)
    AttentionMaskInterface.register('lucere_light', sdpa_mask)
    model.config._attn_implementation = 'lucere_light'


def load_lm(lm_dir, device='cuda', dtype=torch.bfloat16, depth=None):
    """(tokenizer, model, layout): the looped language model with frozen weights, ready for adapters."""
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig
    lm_dir = Path(lm_dir)
    tokenizer = AutoTokenizer.from_pretrained(lm_dir, extra_special_tokens={})
    raw = json.loads((lm_dir / 'config.json').read_text(encoding='utf-8'))
    options = dict(raw.get('text_config') or raw)
    layout, core_first = visits(lm_dir, depth)
    types = options['layer_types']
    if len(types) != len(set(layout)):
        raise ValueError(f'The model has {len(types)} layers, the loop describes {len(set(layout))}')
    options['layer_types'] = [types[p] for p in layout]
    options['num_hidden_layers'] = len(layout)
    options['dtype'] = dtype
    config = Qwen3_5TextConfig(**options)
    with torch.device('meta'):
        model = Qwen3_5ForCausalLM(config)

    first_visit = {p: layout.index(p) for p in layout}
    state = {}
    for shard in sorted(lm_dir.glob('*.safetensors')):
        for name, value in load_file(str(shard), device=str(device)).items():
            if name.startswith('model.visual.'):
                continue
            if not name.startswith('model.language_model.'):
                raise ValueError(f'Unexpected weight in the model: {name}')
            rest = name[len('model.language_model.'):]
            m = re.match(r'layers\.(\d+)\.(.+)$', rest)
            state[f'model.layers.{first_visit[int(m[1])]}.{m[2]}' if m else f'model.{rest}'] = value.to(dtype)
    result = model.load_state_dict(state, strict=False, assign=True)
    if result.unexpected_keys:
        raise ValueError(f'The weights do not match Qwen3.5: {sorted(result.unexpected_keys)[:3]}')

    layers = model.model.layers
    for logical, physical in enumerate(layout):       # later visits reuse the very same tensors
        source = first_visit[physical]
        if logical == source:
            continue
        for name, parameter in layers[source].named_parameters():
            module, _, leaf = name.rpartition('.')
            layers[logical].get_submodule(module).register_parameter(leaf, parameter)
        for name, buffer in layers[source].named_buffers():
            module, _, leaf = name.rpartition('.')
            layers[logical].get_submodule(module).register_buffer(leaf, buffer)
    model.lm_head.weight = model.model.embed_tokens.weight
    model.model.rotary_emb = type(model.model.rotary_emb)(config)
    stray = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if stray:
        raise RuntimeError(f'Weights left uninitialised: {stray[:3]}')

    loop = LoopInjection(lm_dir / 'loop', config.hidden_size, dtype)
    model.model.layers = nn.ModuleList(
        Boundary(layers[i], loop, first=i == first_visit[core_first]) if p == core_first else layers[i] for i, p in enumerate(layout))
    model.loop_injection = loop
    model.to(device).eval().requires_grad_(False)
    return tokenizer, model, layout
