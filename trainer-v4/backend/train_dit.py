# Adapted for Flash LoRA Studio from Lucere AFV1 Trainer 5c7dc1c. See ../NOTICE.
"""The training worker for a LoRA on Flash's DiT, the part that turns music tokens into sound.

  python -m backend.train_dit <run folder>

Same run folder, events and stop file as backend.train. For every song it needs the music tokens (as for the
language model) and the latent of the recording (latents.py); the DiT then learns, on short excerpts, to paint
that latent from those tokens: flow matching, the way the model itself was trained. One "epoch" is as many
excerpts as it takes to cover every training song once.
"""
import json, math, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import comfyui, flash_dit, jobs, latents, paths, tokens
from .memory import LOOK_EVERY, Checkpointing
from .train import Run, optimizer_to, prepare

PROMPT_ROWS, LYRIC_ROWS = 192, 384       # how much of the encoded caption and lyrics an excerpt is given: the recipe that was tested
CHECK_TIMES = (0.2, 0.5, 0.8, 0.95)      # the noise levels a check measures at, always the same ones
CHECK_WINDOWS = 4


def encode_songs(run, songs):
    """The latent of every song; the encoder is loaded only if some song is not in the cache yet."""
    encoder = None
    ms2 = run.cfg.get('dit_encoder','acespec')=='ms2'
    luni=run.cfg.get('dit_encoder')=='luni'
    revision=None
    if luni:
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'studio'))
        import variants
        revision='luni-'+variants.PINS['luni']['spec_encoder_4096.safetensors'][2]
    if ms2:
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'studio'))
        import flash_tools
    out = []
    for i, song in enumerate(songs, 1):
        try:
            if encoder is None and (ms2 or latents.cached(song['path'],revision) is None):
                run.emit('stage', stage='encoder', message='Loading the audio encoder')
                if luni:
                    variants.load_luni()
                    from _studio_luni.ace_spec_encoder_v2 import AceSpecEncoderV2
                    encoder=AceSpecEncoderV2.from_pretrained(variants.location('luni'),device='cuda')
                else:
                    encoder = flash_tools.load('ms2','cuda') if ms2 else latents.load_encoder('cuda')
            if ms2:
                out.append(latents.ms2_latent(encoder,song['path'],flash_tools.PINS['ms2']['revision']))
            else:
                out.append(latents.song_latent(encoder, song['path'],revision))
            run.emit('tokenize', i=i, n=len(songs), name=song['name'], what='latent', seconds=round(len(out[-1]) / 25))
        except Exception as error:
            if ms2 or luni:raise
            out.append(None)
            run.emit('skip', name=song['name'], reason=f'audio not converted to a latent: {error}')
        if run.stop_requested():
            break
    del encoder
    torch.cuda.empty_cache()
    return out + [None] * (len(songs) - len(out))


def main(folder):
    run = Run(folder)
    cfg = run.cfg
    kind = cfg['tokenizer']
    encoder_id = f"{paths.ENCODER['repo']}@{paths.ENCODER['revision'][:12]}"
    if cfg.get('dit_encoder')=='luni':
        encoder_id='Luni/ACE-Music-V1-Flash-Studio@95743a8baa81'
    if cfg.get('dit_encoder')=='ms2':
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'studio'))
        from flash_tools import PINS
        encoder_id=PINS['ms2']['repo']+'@'+PINS['ms2']['revision'][:12]
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('No NVIDIA graphics card available to PyTorch')
        seed = cfg.get('seed', 7)
        torch.manual_seed(seed); rng = random.Random(seed)
        gpu = torch.cuda.get_device_properties(0)
        run.emit('start', gpu=gpu.name, vram_gb=round(gpu.total_memory / 2**30, 1), songs=len(cfg['songs']))

        run.emit('stage', stage='tokens', message='Converting songs to tokens')
        all_codes = prepare(run, cfg['songs'], kind, Path(cfg['model_dir']) / 'lm')
        all_codes += [None] * (len(cfg['songs']) - len(all_codes))
        if run.stop_requested():
            run.emit('stopped', message='Stopped before training began'); return
        run.emit('stage', stage='latents', message='Converting songs to latents')
        all_latents = encode_songs(run, [s for s, c in zip(cfg['songs'], all_codes) if c is not None])
        if run.stop_requested():
            run.emit('stopped', message='Stopped before training began'); return
        data = []
        ready = iter(all_latents)
        for song, codes in zip(cfg['songs'], all_codes):
            if codes is None:
                continue
            z = next(ready)
            if z is None:
                continue
            _, head, _ = tokens.song_tokens(None, song['path'], kind, song)  # from the cache: where the song starts
            z = latents.aligned(z, codes, head)
            n = min(len(z), len(codes))
            if n < 250:
                run.emit('skip', name=song['name'], reason='under 10 seconds of sound once the silence is removed')
                continue
            data.append(dict(song=song, z=torch.from_numpy(z[:n].astype(np.float32)), codes=torch.from_numpy(codes[:n].astype(np.int64))))
        train = [d for d in data if d['song'].get('role') != 'held']
        held = [d for d in data if d['song'].get('role') == 'held']
        if not train:
            raise RuntimeError('No usable song for training')

        dit_dir = Path(cfg['model_dir']) / 'dit'
        run.emit('stage', stage='conditions', message='Reading captions and lyrics')
        # The DiT is given the description the language model writes in its plan, which has no trigger word in it.
        texts = [flash_dit.condition_texts(d['song'], len(d['z']), d['song']['caption'].strip()) for d in data]
        for d, (prompt, lyric) in zip(data, flash_dit.encode_conditions(dit_dir, texts)):
            if cfg.get('full_conditioning'):
                d['prompt'], d['lyric'] = prompt, lyric
            else:
                d['prompt'], d['lyric'] = prompt[:, :PROMPT_ROWS], lyric[:, :LYRIC_ROWS]
        if run.stop_requested():
            run.emit('stopped', message='Stopped before training began'); return

        run.emit('stage', stage='model', message='Loading the Flash model')
        flash_dit.use_fast_delta_rule()
        model, silence, sampler = flash_dit.load_dit(dit_dir)
        params = flash_dit.add_lora(model, cfg['rank'], cfg['alpha'])
        memory = model.transformer.memory = Checkpointing(len(model.transformer.layers), cfg.get('checkpointing', 'auto'))
        shift = float(sampler.get('shift', 1.0))
        window = int(cfg['window'])
        for d in data:
            d['z'], d['codes'] = d['z'].cuda(), d['codes'].cuda()

        def move(device):         # for a pause: the model, the songs kept on the card and the optimizer's memory
            nonlocal silence
            model.to(device); silence = silence.to(device); optimizer_to(opt, device)
            for d in data:
                for key in ('z', 'codes', 'prompt', 'lyric'):
                    d[key] = d[key].to(device)

        def excerpt(d, start):
            end = min(len(d['z']), start + window)
            return d['z'][start:end], d['codes'][start:end]

        def flow_loss(d, start, t, noise_seed=None):
            """How far the model's velocity is from the true one for an excerpt blended with noise at level t."""
            z, codes = excerpt(d, start)
            generator = torch.Generator(device='cuda').manual_seed(noise_seed) if noise_seed is not None else None
            noise = torch.randn(z.shape, device='cuda', generator=generator)
            source = silence.repeat(math.ceil(len(z) / len(silence)), 1)[:len(z)]
            time_at = torch.tensor([t], device='cuda')
            predicted = model((1 - t) * z + t * noise, source, codes, time_at, d['prompt'], d['lyric'])
            return F.mse_loss(predicted.float(), noise - z)

        per_epoch = [i for i, d in enumerate(train) for _ in range(max(1, round(len(d['z']) / window)))]
        total = math.ceil(len(per_epoch) * cfg['epochs'])
        warmup = max(3, round(total * 0.05))
        opt = torch.optim.AdamW(params.values(), lr=cfg['lr'], betas=(0.9, 0.99), weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
        check = {'train': train[:3]}
        if held:
            check['held'] = held

        @torch.no_grad()
        def verify(step, epoch):
            """The same excerpts, noise and noise levels every time, so that the numbers of two checks compare."""
            out = {}
            for name, rows in check.items():
                losses = []
                for n, d in enumerate(rows):
                    room = max(0, len(d['z']) - window)
                    for w in range(CHECK_WINDOWS):
                        start = int(room * (w + 0.5) / CHECK_WINDOWS)
                        losses += [flow_loss(d, start, t, 7000 + 13 * n + w).item() for t in CHECK_TIMES]
                out[name] = round(float(np.mean(losses)), 4)
            run.emit('val', step=step, epoch=round(epoch, 2), **out)
            return out

        def save(epoch, step, name=None):
            name = name or jobs.lora_name(run.folder.name, f'e{int(round(epoch)):02d}', 'dit')
            from .lora import save_lora
            meta = dict(target='dit', rank=cfg['rank'], alpha=cfg['alpha'], step=step, epoch=round(epoch, 2), base='ACE-Music-V1-Flash',
                        tokenizer=kind, window=window, encoder=encoder_id)
            save_lora(params, run.folder / name, meta)
            if cfg.get('comfyui'):
                comfyui.save(params, run.folder / name, meta)
            run.emit('saved', file=name, epoch=round(epoch, 2), step=step)
            return name

        # Keeping the best LoRA and stopping early work as in backend.train, on the held-out songs' number.
        keep_best = bool(cfg.get('keep_best')) and bool(held)
        patience = float(cfg.get('patience') or 0) if held else 0.0
        min_delta = float(cfg.get('min_delta') or 0.0)
        best = dict(loss=None, file=None, epoch=None)
        mark = dict(loss=None, epoch=0.0)

        def judge(held_loss, step, epoch):
            if keep_best and (best['loss'] is None or held_loss < best['loss']):
                old = best['file']
                name = save(epoch, step)
                if old and old != name:
                    (run.folder / old).unlink(missing_ok=True)
                    comfyui.remove(run.folder / old)
                best.update(loss=held_loss, file=name, epoch=round(epoch, 2))
            elif held and (best['loss'] is None or held_loss < best['loss']):
                best.update(loss=held_loss, epoch=round(epoch, 2))
            if mark['loss'] is None or held_loss < mark['loss'] - min_delta:
                mark.update(loss=held_loss, epoch=epoch)
                return False
            return patience > 0 and epoch - mark['epoch'] >= patience - 1e-6

        run.emit('stage', stage='training', message='Training', total=total, train=len(train), held=len(held),
                 parameters_m=round(sum(p.numel() for p in params.values()) / 1e6, 1), warmup=warmup, per_epoch=len(per_epoch))
        bench=cfg.get("benchmark_steps",0)
        base = verify(0, 0) if not bench else {"held":0}
        if held:
            mark['loss'] = base['held']
        step = frames = 0; t0 = time.time(); recent = []
        # caption, lyrics, the two single rows and the audio: the excerpts are all alike, so one choice serves them all
        rows = max(d['prompt'].shape[1] + d['lyric'].shape[1] + 2 + min(window, len(d['z'])) for d in train)
        looked = None
        next_save = float(cfg['save_every']); next_val = float(cfg['val_every'])
        stopped = early = False
        while step < total and not stopped and not early:
            order = per_epoch[:]; rng.shuffle(order)
            for index in order:
                if run.pause_requested():
                    t0 += run.pause(move); looked = None
                    if run.stop_requested():
                        stopped = True
                        break
                if bench:
                    torch.cuda.synchronize()
                    started=time.perf_counter()
                d = train[index]
                start = rng.randrange(max(1, len(d['z']) - window + 1))
                u = rng.random()
                t = min(0.98, max(0.02, shift * u / (1 + (shift - 1) * u)))
                loss = None
                for full in (False, True):      # out of memory with some layers not checkpointed: once more with all of them
                    look = full or looked is None or step < 2 or time.time() - looked > LOOK_EVERY or memory.slowed
                    if look:
                        torch.cuda.empty_cache()
                        memory.plan(rows, full); looked = time.time()
                    try:
                        loss = flow_loss(d, start, t)
                        loss.backward()
                    except torch.OutOfMemoryError:
                        loss = None
                    if loss is not None:
                        memory.done()
                        break
                    if not memory.keep:
                        raise RuntimeError('Not enough graphics memory for excerpts this long: lower the excerpt length')
                    memory.failed(); opt.zero_grad(set_to_none=True)
                torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1; frames += min(window, len(d['z'])); recent.append(loss.item())
                epoch = step / len(per_epoch); el = time.time() - t0
                if bench:
                    torch.cuda.synchronize()
                    run.emit('bench',step=step,seconds=time.perf_counter()-started,loss=loss.item(),kept=memory.keep,peak=memory.peak/2**30,reserved=memory.reserved/2**30)
                    if step>=bench:return
                    continue
                if step % 5 == 0 or step == total:
                    run.emit('step', step=step, total=total, epoch=round(epoch, 2), loss=round(float(np.mean(recent)), 4),
                             tok_s=round(frames / el), peak_gb=round(memory.peak / 2**30, 1),
                             reserved_gb=round(memory.reserved / 2**30, 1), kept=memory.keep, layers=memory.layers, eta_min=round((total - step) * el / step / 60, 1),
                             lr=sched.get_last_lr()[0])
                    recent = []
                if epoch >= next_val - 1e-9 or step == total:
                    out = verify(step, epoch)
                    while next_val <= epoch + 1e-9:
                        next_val += float(cfg['val_every'])
                    if 'held' in out and judge(out['held'], step, epoch):
                        early = True
                if not keep_best and (epoch >= next_save - 1e-9 or step == total or early):
                    save(epoch, step)
                    while next_save <= epoch + 1e-9:
                        next_save += float(cfg['save_every'])
                if step >= total or early:
                    break
                if run.stop_requested():
                    stopped = True
                    break
        best_text = f'{best["file"]} (epoch {best["epoch"]:g})' if best['file'] else None
        if stopped and keep_best and best['file']:
            run.emit('stopped', message=f'Training stopped: the best LoRA is {best_text}')
        elif stopped:
            name = save(step / len(per_epoch), step, jobs.lora_name(run.folder.name, 'stopped', 'dit'))
            run.emit('stopped', message=f'Training stopped: the state reached is saved in {name}')
        elif early:
            message = f'Stopped early: no clear improvement on the held-out songs for {patience:g} epochs'
            run.emit('done', minutes=round((time.time() - t0) / 60, 1), early=True,
                     message=message + (f'. Best LoRA: {best_text}' if best_text else ''))
        else:
            run.emit('done', minutes=round((time.time() - t0) / 60, 1), message=f'Best LoRA: {best_text}' if best_text else None)
    except Exception as error:
        import traceback
        traceback.print_exc()
        run.emit('error', message=f'{type(error).__name__}: {error}')
        sys.exit(1)
    finally:
        run.mark.unlink(missing_ok=True)
        (run.folder / 'pause').unlink(missing_ok=True)


if __name__ == '__main__':
    main(sys.argv[1])
