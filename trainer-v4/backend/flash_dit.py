# Adapted for Flash LoRA Studio from Lucere AFV1 Trainer 5c7dc1c. See ../NOTICE.
"""ACE Music V1 Flash's DiT, loaded for training without the official engine.

The DiT is the part of Flash that turns the music tokens written by the language model into sound: given one
token per frame (25 per second), the caption and the lyrics, it denoises a 128-channel latent that the audio
decoder then plays. The released checkpoint (dit/weights.safetensors) holds three towers of Qwen3.5 layers: two
small causal ones that read the caption and the lyrics, and the 24-layer backbone. The backbone runs its
linear-attention layers alternately forwards and backwards, and in its last six layers the audio rows also read
a few learned "refiner" rows. This file rebuilds that with stock Transformers layers, following the construction
of the official runtime (acemusic/backend/pytorch/dit.py, dit_model.py, dit_tower.py and lm/conditions.py), so
that a LoRA trained here fits the model the engine runs.
"""
import json, math, re, warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

REQUIRED = ('dit/weights.safetensors', 'dit/config.json', 'dit/tokenizer/tokenizer.json')
from .text_format import INSTRUCTION, TEXT_LIMITS, condition_texts, _meta
TARGETS = ('linear_attn.in_proj_qkv', 'linear_attn.in_proj_z', 'linear_attn.out_proj', 'self_attn.q_proj', 'self_attn.k_proj',
           'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')
REFINER_FROM = 18                                    # the backbone layers from here on read the refiner rows
_DTYPES = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32, 'I64': torch.int64}


def check_model_dir(folder):
    """What is missing in this Flash folder to train its DiT; an empty list means it is usable."""
    folder = Path(folder)
    return [f'Missing {name}' for name in REQUIRED if not (folder / name).is_file()]


# ---------------------------------------------------------------- the two texts the DiT reads
# ---------------------------------------------------------------- reading the checkpoint
def map_tensors(path, mode='r', with_file=False):
    """Every tensor of a safetensors file as a view of the file on disk, nothing loaded until it is used.

    The DiT file is close to 6 GB; mapping it keeps it out of memory, and with mode 'r+' a tensor written
    through its view is written to the file (how a LoRA is merged into a copy of it). with_file also returns
    the mapping itself, to flush it.
    """
    data = np.memmap(path, dtype=np.uint8, mode=mode)
    size = int.from_bytes(data[:8].tobytes(), 'little')
    header = json.loads(data[8:8 + size].tobytes())
    header.pop('__metadata__', None)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)        # a read-only mapping is what is wanted here
        for name, entry in header.items():
            begin, end = (8 + size + offset for offset in entry['data_offsets'])
            out[name] = torch.from_numpy(data[begin:end]).view(_DTYPES[entry['dtype']]).reshape(entry['shape'])
    return (out, data) if with_file else out


def _qwen():
    from transformers.models.qwen3_5 import modeling_qwen3_5
    return modeling_qwen3_5


# ---------------------------------------------------------------- linear attention fast enough to train through
def fast_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                    use_qk_l2norm_in_kernel=False, **kwargs):
    """The chunked gated delta rule of Qwen3.5's linear attention, with every chunk of a sequence solved at once.

    Transformers' plain-PyTorch version walks through each 64-token chunk one token at a time, which is slow
    and heavy to train through. Inside a chunk the tokens depend on each other through a strictly lower
    triangular matrix L, so (I - L) is inverted in six doubling steps instead of 64 single ones; only the memory
    carried from one chunk to the next is still a loop. Same results as the original up to rounding. Cases this
    does not cover (a starting state, a final state asked for, another chunk size) go to the original.
    """
    if initial_state is not None or output_final_state or chunk_size != 64 or kwargs.get('cu_seqlens') is not None:
        return _original_delta_rule(query, key, value, g, beta, chunk_size, initial_state, output_final_state,
                                    use_qk_l2norm_in_kernel, **kwargs)
    dtype, length = query.dtype, query.shape[1]
    if use_qk_l2norm_in_kernel:
        query, key = _qwen().l2norm(query, dim=-1), _qwen().l2norm(key, dim=-1)

    def chunks(x):          # [batch, length, heads, dim] -> [batch, heads, chunks, 64, dim], zero padded
        if x.ndim == 3:
            x = x.unsqueeze(-1)
        return F.pad(x.transpose(1, 2).float(), (0, 0, 0, (-length) % 64)).unflatten(2, (-1, 64))

    q, k, v, s, b = map(chunks, (query, key, value, g, beta))
    q = q / math.sqrt(q.shape[-1])
    s = s.cumsum(-2)                                                    # log of the decay since the chunk began
    decay = (s - s.transpose(-1, -2)).tril().exp().tril()
    lower = (-(k * b @ k.transpose(-1, -2)) * decay).tril(-1)
    inverse = lower.new_ones((*lower.shape[:-2], 64, 1, 1))             # (I - L)^-1, built from 1x1 blocks upwards
    for d in (1, 2, 4, 8, 16, 32):
        block = lower.unflatten(-2, (-1, 2 * d)).unflatten(-1, (-1, 2 * d)).diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
        top, bottom = inverse[..., 0::2, :, :], inverse[..., 1::2, :, :]
        corner = bottom @ block[..., d:, :d] @ top
        inverse = torch.cat((torch.cat((top, torch.zeros_like(top)), -1), torch.cat((corner, bottom), -1)), -2)
    inverse = inverse.squeeze(-3)
    u = inverse @ (v * b)
    w = inverse @ (k * b * s.exp())
    out = []
    memory = torch.zeros((*q.shape[:2], k.shape[-1], v.shape[-1]), device=q.device)
    for i in range(q.shape[2]):
        qi, ki, si = q[:, :, i], k[:, :, i], s[:, :, i]
        residual = u[:, :, i] - w[:, :, i] @ memory
        out.append((qi * si.exp()) @ memory + ((qi @ ki.transpose(-1, -2)) * decay[:, :, i]) @ residual)
        last = si[:, :, -1:]
        memory = last.exp() * memory + (ki * (last - si).exp()).transpose(-1, -2) @ residual
    return torch.cat(out, dim=2)[:, :, :length].transpose(1, 2).contiguous().to(dtype), None


_original_delta_rule = None


def use_fast_delta_rule(on=True):
    """Make Transformers' Qwen3.5 layers in this process use fast_delta_rule (or, with False, their own again)."""
    global _original_delta_rule
    qwen = _qwen()
    if _original_delta_rule is None:
        _original_delta_rule = qwen.torch_chunk_gated_delta_rule
    qwen.torch_chunk_gated_delta_rule = fast_delta_rule if on else _original_delta_rule


# ---------------------------------------------------------------- the towers
def _gdn_query(mixer, hidden):
    """The query rows a linear-attention layer worked with: its projection's first channels after the causal convolution."""
    width = mixer.key_dim
    projected = mixer.in_proj_qkv(hidden)[..., :width].transpose(1, 2)
    query = _qwen().causal_conv1d_fn(projected, mixer.conv1d.weight[:width, 0], None, activation=mixer.activation)
    return query.transpose(1, 2).reshape(*hidden.shape[:2], -1, mixer.head_k_dim)


def _attention_query(mixer, hidden, positions):
    """The query rows a full-attention layer worked with: normalised and rotated to their positions."""
    projected = mixer.q_proj(hidden).reshape(*hidden.shape[:2], -1, 2 * mixer.head_dim)
    query = mixer.q_norm(projected[..., :mixer.head_dim]).transpose(1, 2)
    query, _ = _qwen().apply_rotary_pos_emb(query, query, *positions)
    return query.transpose(1, 2)


class Tower(nn.Module):
    """A stack of Qwen3.5 layers holding one tower of the checkpoint. `bidirectional` is the backbone's way of
    running: full attention sees the whole sequence, and every other linear-attention layer scans it backwards."""

    def __init__(self, spec, state, norm, device, bidirectional):
        super().__init__()
        from transformers import Qwen3_5TextConfig
        qwen = _qwen()
        config = Qwen3_5TextConfig.from_dict(dict(spec), attn_implementation='sdpa')
        self.bidirectional = bidirectional
        with torch.device('meta'):
            self.layers = nn.ModuleList(qwen.Qwen3_5DecoderLayer(config, i) for i in range(config.num_hidden_layers))
            self.norm = qwen.Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
        for layer in self.layers:
            if hasattr(layer, 'self_attn'):
                layer.self_attn.is_causal = not bidirectional
        refiner = [key for key in state if key.rsplit('.', 1)[-1] in ('refiner_key', 'refiner_value', 'refiner_scale')]
        if bool(refiner) != bidirectional or any(int(key.split('.')[1]) < REFINER_FROM for key in refiner):
            raise ValueError('This DiT checkpoint is not laid out like ACE Music V1 Flash')
        self.refiner = bool(refiner)
        for key in refiner:
            _, index, name = key.split('.')
            self.layers[int(index)].register_buffer(name, state[key])
        self.load_state_dict({**state, 'norm.weight': norm}, assign=True, strict=True)
        with torch.device(device):
            self.rotary = qwen.Qwen3_5TextRotaryEmbedding(config)
        self.memory = None              # for training: the Checkpointing that chooses which layers are checkpointed
        self.requires_grad_(False)
        self.eval()

    def positions(self, length, dtype):
        device = self.rotary.inv_freq.device
        return self.rotary(torch.empty(0, device=device, dtype=dtype), torch.arange(length, device=device)[None, :])

    def layer(self, index, layer, hidden, positions, reverse, audio_start):
        linear = hasattr(layer, 'linear_attn')
        backwards = self.bidirectional and linear and index % 2 == 1
        if not (self.refiner and index >= REFINER_FROM):
            if backwards:
                # only the mixer looks across positions, so running the whole layer in scan order is the same thing
                return layer(hidden[:, reverse], position_embeddings=positions)[:, reverse]
            return layer(hidden, position_embeddings=positions)
        # A refiner layer: after the mixer and before the first residual, the audio rows read the learned rows.
        normed = layer.input_layernorm(hidden)
        if linear:
            scan = normed[:, reverse] if backwards else normed
            mixed, query = layer.linear_attn(scan), _gdn_query(layer.linear_attn, scan)
            if backwards:
                mixed, query = mixed[:, reverse], query[:, reverse]
        else:
            mixed, _ = layer.self_attn(normed, positions, None)
            query = _attention_query(layer.self_attn, normed, positions)
        heads, width = query.shape[-2:]
        keys = layer.refiner_key.unflatten(-1, (heads, width)).transpose(0, 1).expand(len(hidden), -1, -1, -1)
        values = layer.refiner_value.unflatten(-1, (heads, width)).transpose(0, 1).expand(len(hidden), -1, -1, -1)
        rows = query[:, audio_start:].transpose(1, 2)
        read = F.scaled_dot_product_attention(rows.contiguous(), keys.contiguous(), values.contiguous())
        read = read.transpose(1, 2).flatten(2)
        audio = mixed[:, audio_start:] + (layer.refiner_scale * read).to(mixed.dtype)
        residual = hidden + torch.cat((mixed[:, :audio_start], audio), dim=1)
        return residual + layer.mlp(layer.post_attention_layernorm(residual))

    def forward(self, hidden, positions, reverse=None, audio_start=None):
        for index, layer in enumerate(self.layers):
            step = lambda x, index=index, layer=layer: self.layer(index, layer, x, positions, reverse, audio_start)
            if not torch.is_grad_enabled():
                hidden = step(hidden)
            elif self.memory is not None:
                hidden = self.memory.run(index, step, hidden)
            else:                       # only one layer's graph is kept in memory at a time
                hidden = checkpoint(step, hidden, use_reentrant=False)
        return self.norm(hidden)


class _TimeEmbedding(nn.Module):
    def __init__(self, hidden, frequencies=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequencies, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.frequencies = frequencies

    def forward(self, t):
        half = self.frequencies // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t.reshape(-1, 1).float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(self.mlp[0].weight.dtype))


class FlowModel(nn.Module):
    """The DiT around its backbone: what goes in for each audio frame, and the velocity that comes out.

    The module names are the names of the tensors in the checkpoint.
    """

    def __init__(self, hidden, text_width, state):
        super().__init__()
        self.target_proj = nn.Linear(128, hidden)
        self.src_proj = nn.Linear(128, hidden)
        self.proj_in = nn.Conv1d(4 * hidden, hidden, 1)
        self.proj_out = nn.ConvTranspose1d(hidden, hidden, 1)
        self.prompt_proj = nn.Linear(text_width, hidden)
        self.lyric_proj = nn.Linear(text_width, hidden)
        self.flow_head = nn.Linear(hidden, 128)
        self.t_embed = _TimeEmbedding(hidden)
        self.embeddings = nn.Module()
        for name in ('mask_embed', 'time_embed', 'ace_music_token_embed'):
            setattr(self.embeddings, name, nn.Embedding(*state[f'embeddings.{name}.weight'].shape))
        self.embeddings.ace_music_token_proj = nn.Linear(self.embeddings.ace_music_token_embed.embedding_dim, hidden, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.empty(1, 1, hidden))
        self.transformer = None

    def forward(self, value, source, music_tokens, time, prompt, lyric):
        """The velocity the model predicts for one stretch of one song.

        value: the noisy latent [frames, 128]; source: the "nothing to start from" latent of the same length;
        music_tokens: [frames]; time: [1], from 0 (clean) to 1 (noise); prompt, lyric: the encoded texts.
        """
        dtype, frames, device = self.proj_in.weight.dtype, len(value), value.device
        at = torch.arange(frames, device=device)
        table = self.embeddings.time_embed
        marks = torch.where(at % 5 == 0, (at // 5 + 1).clamp_max(table.num_embeddings - 1), 0)      # one mark every fifth frame
        whole = self.embeddings.mask_embed(torch.ones_like(music_tokens))                         # "generate everything"
        audio = torch.cat([self.target_proj(value.to(dtype)), self.src_proj(source.to(dtype)), whole, table(marks)], dim=-1)
        audio = F.linear(audio, self.proj_in.weight[:, :, 0], self.proj_in.bias)
        audio = audio + self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(music_tokens))
        prompt, lyric = self.prompt_proj(prompt), self.lyric_proj(lyric)
        # one sequence: caption, lyrics, the empty voice reference, the time, then the audio frames
        packed = torch.cat([prompt, lyric, self.vocal_ref_encoder.null_token.to(prompt.dtype),
                            self.t_embed(time).unsqueeze(1), audio.unsqueeze(0)], dim=1)
        length = packed.shape[1]
        hidden = self.transformer(packed, self.transformer.positions(length, packed.dtype),
                                  reverse=torch.arange(length - 1, -1, -1, device=device), audio_start=length - frames)
        out = F.linear(hidden[0, length - frames:], self.proj_out.weight[:, :, 0].T, self.proj_out.bias)
        return self.flow_head(out)


def _device(x,device):
    if str(device).startswith('cuda') and x.dtype==torch.bfloat16 and torch.cuda.get_device_capability()[0]<8:
        return x.to(device,dtype=torch.float32)
    return x.to(device)

def _take(tensors, prefix, device):
    return {key[len(prefix):]: _device(tensors.pop(key),device) for key in [k for k in tensors if k.startswith(prefix)]}


def _config(dit_dir):
    config = json.loads((Path(dit_dir) / 'config.json').read_text(encoding='utf-8'))
    if config.get('patch_size') != 1:
        raise ValueError('This DiT checkpoint is not laid out like ACE Music V1 Flash')
    return config


@torch.no_grad()
def encode_conditions(dit_dir, pairs, device='cuda', progress=None):
    """[(caption states, lyrics states)] for a list of (caption text, lyrics text), as the DiT is given them.

    The two text towers (2.8 GB) are loaded for this and released afterwards: a song's texts never change, so
    they are read once before training starts.
    """
    from transformers import AutoTokenizer
    dit_dir = Path(dit_dir)
    config = _config(dit_dir)
    tokenizer = AutoTokenizer.from_pretrained(dit_dir / 'tokenizer', local_files_only=True)
    tensors = map_tensors(dit_dir / 'weights.safetensors')
    out = [[None, None] for _ in pairs]
    for slot, (name, prefix) in enumerate((('prompt', 'prompt_encoder'), ('lyric', 'lyrics_encoder'))):
        tower = Tower(config['text_tower'], _take(tensors, f'{prefix}.transformer.', device),
                      _device(tensors.pop(f'{prefix}.norm.weight'),device), device, bidirectional=False)
        table = tensors.pop(f'{prefix}.embed_tokens.weight')        # half a GB of rows: only the ones needed are read
        done = {}
        for i, pair in enumerate(pairs):
            text = pair[slot]
            if text not in done:
                ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=TEXT_LIMITS[name], return_tensors='pt').input_ids
                rows = _device(table[ids[0]].unsqueeze(0),device)
                done[text] = tower(rows, tower.positions(ids.shape[1], rows.dtype))
                if not torch.isfinite(done[text]).all():
                    raise RuntimeError('The DiT text tower returned values that are not numbers')
            out[i][slot] = done[text]
            if progress:
                progress(slot * len(pairs) + i + 1, 2 * len(pairs))
        del tower, done
        torch.cuda.empty_cache()
    return [tuple(pair) for pair in out]


def load_dit(dit_dir, device='cuda'):
    """(model, silence, settings): the DiT backbone with frozen weights, ready for adapters.

    silence is the latent the model is given as "nothing to start from" (repeat it to the length needed);
    settings are the sampler's values from the checkpoint (shift is the one training uses).
    """
    dit_dir = Path(dit_dir)
    config = _config(dit_dir)
    tensors = map_tensors(dit_dir / 'weights.safetensors')
    for key in [k for k in tensors if k.startswith(('prompt_encoder.', 'lyrics_encoder.')) or k in ('prompt_null_emb', 'lyrics_null_emb')]:
        del tensors[key]
    backbone = Tower(config['tower'], _take(tensors, 'model.transformer.', device),
                     _device(tensors.pop('model.final_norm.weight'),device), device, bidirectional=True)
    silence = _device(tensors.pop('silence_latents')[0],device)
    state = _take(tensors, 'model.', device)
    if tensors:
        raise ValueError(f'Unexpected weight in the DiT: {sorted(tensors)[0]}')
    with torch.device('meta'):
        model = FlowModel(config['tower']['hidden_size'], config['text_tower']['hidden_size'], state)
    model.load_state_dict(state, strict=True, assign=True)
    model.transformer = backbone
    model.to(device).eval().requires_grad_(False)
    return model, silence, config['sampler']


# ---------------------------------------------------------------- LoRA
class Adapted(nn.Module):
    """A linear layer plus its LoRA. The added part is computed in full precision: the model itself is bfloat16."""

    def __init__(self, base, A, B, scale):
        super().__init__()
        self.base, self.A, self.B, self.scale, self.on = base, A, B, scale, True

    def forward(self, x):
        out = self.base(x)
        if not self.on:
            return out
        return out + (F.linear(F.linear(x.float(), self.A), self.B) * self.scale).to(out.dtype)


def add_lora(model, rank, alpha):
    """Put a LoRA on every large matrix of the backbone's layers and on the output head.

    Returns the trainable tensors under the names they are saved with: the name of the adapted tensor in
    dit/weights.safetensors followed by ".A" [rank, in] or ".B" [out, rank].
    """
    params = {}
    for name, base in list(model.named_modules()):
        if not isinstance(base, nn.Linear):
            continue
        part = name.split('.', 3)[3] if name.startswith('transformer.layers.') and name.count('.') >= 3 else None
        if name != 'flow_head' and part not in TARGETS:
            continue
        key = f'model.{name}.weight'
        A = nn.Parameter(torch.randn(rank, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        parent, _, leaf = name.rpartition('.')
        setattr(model.get_submodule(parent) if parent else model, leaf, Adapted(base, A, B, alpha / rank))
        params[key + '.A'], params[key + '.B'] = A, B
    return params


def set_lora(model, on):
    """Switch every LoRA of the model on or off (off = the original model)."""
    for module in model.modules():
        if isinstance(module, Adapted):
            module.on = on


def merge(model_dir, lora_path, out_dir, strength=1.0):
    """A complete Flash model folder with the LoRA baked into the DiT.

    dit/weights.safetensors is a copy of the original with the adapted matrices rewritten in place (about 6 GB);
    lm/ and decoder/ are links to the original folders. Give the folder to the engine as its models folder.
    """
    import shutil
    from safetensors import safe_open
    from safetensors.torch import load_file
    from . import lora as lm_lora
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    with safe_open(str(lora_path), 'pt') as f:
        meta = f.metadata() or {}
    if meta.get('target') != 'dit':
        raise ValueError('This file is not a LoRA for the DiT')
    scale = float(meta['alpha']) / float(meta['rank']) * float(strength)
    lora = load_file(str(lora_path))
    (out_dir / 'dit').mkdir(parents=True, exist_ok=True)
    for item in (model_dir / 'dit').iterdir():
        if item.is_dir():
            shutil.copytree(item, out_dir / 'dit' / item.name, dirs_exist_ok=True)
        else:
            shutil.copy2(item, out_dir / 'dit' / item.name)
    weights, file = map_tensors(out_dir / 'dit' / 'weights.safetensors', 'r+', with_file=True)
    count = 0
    for key in sorted(k[:-2] for k in lora if k.endswith('.A')):
        if key not in weights or weights[key].shape != (lora[key + '.B'].shape[0], lora[key + '.A'].shape[1]):
            raise ValueError(f'The LoRA does not match this model: {key}')
        weights[key].copy_((weights[key].double() + lora[key + '.B'].double() @ lora[key + '.A'].double() * scale).to(weights[key].dtype))
        count += 1
    file.flush()
    del weights, file
    lm_lora.link_parts(model_dir, out_dir, ('lm', 'decoder'))
    lm_lora.write_notice(model_dir, out_dir, 'dit/weights.safetensors', Path(lora_path).name, count, 'DiT', strength)
    return count
