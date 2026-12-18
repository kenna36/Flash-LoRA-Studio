# Flash LoRA Studio

A local Windows workbench for training **ACE Music v1 Flash** LoRAs. Prepare your tracks, compare training runs, and audition the resulting adapters in one browser window.

![Training controls and job preview](docs/training.png)

---

## 🎵 Latest Update — SheetSage2 Cover Mode & Custom Theme

This fork adds a **Cover Mode powered by SheetSage2** and a refreshed UI theme on top of the original Flash LoRA Studio.

### 🎼 SheetSage2 Cover Mode
- Added a **Cover Mode** workflow using **SheetSage2** for cover creation and sheet/score-assisted generation.
- Added UI support and helper scripts:
  - `add_cover_ui.py`
  - `add_cover_upload.py`
  - `Optional_Scores.bat`
- Cover assets and optional score extraction work alongside the existing dataset, generation, and library workflows.

### 🎨 Custom Theme
- Replaced the default amber/orange accents with:
  - **Cyan** active tabs, links, progress bars, buttons, and loss charts
  - **White** primary text for better readability
  - **Green** icons, status dots, and ready indicators
- Fixed UTF-8 encoding so symbols like `·` and `—` display correctly.

> Note: Custom trained LoRAs, model weights, and local outputs stay **local only** — they are excluded from Git via `.gitignore`.

---

## What can I train?

| Target | What it changes |
| --- | --- |
| LM | How prompts and lyrics translate into audio tokens |
| DiT | How audio tokens become sound |
| Both | Two separate adapters, trained in sequence for each tokenizer |

Pick HoppouAI LM, HoppouAI v1, Wannabe V3, or compare several. Set rank, learning rate, checkpointing and validation separately. Save a preset, preview the queue, and monitor progress. For LM runs you can schedule samples with custom lyrics and a base comparison.

## Install on Windows

Test machine — Windows 11, RTX 2080 Ti (11 GB), 32 GB RAM. Allow **50 GB free** to start, plus room for your music, checkpoints and optional downloads. Each merged DiT can take another 6 GB. The installer uses CUDA 12.6 wheels. Other GPU architectures are unverified.

1. Install a recent NVIDIA driver, [Git for Windows](https://git-scm.com/download/win) and [uv](https://docs.astral.sh/uv/getting-started/installation/). Open a fresh terminal.
2. Run `git clone https://github.com/ThuGie/Flash-LoRA-Studio.git` in a short, writable folder. *(Or clone this fork: `https://github.com/kenna36/Flash-LoRA-Studio.git`)*
3. Double-click **Setup.bat**. It installs isolated Python environments, downloads the engine, weights and tokenizers, and checks CUDA. Wait for **Ready**. If interrupted, rerun setup.
4. Double-click **Flash_Studio.bat** and open [localhost](http://127.0.0.1:7867/). Keep the console open. Use the app locally only.

Existing installations should rerun **Setup.bat** after updating to install the Studio tokenizer dependencies.

## Long training lyrics

**Datasets** shows the LM character count and DiT token counts. **Review queue** checks the selected targets, trigger and sequence length. Studio removes extra whitespace in the training copy. New DiT runs use up to 512 prompt and 2,048 lyric tokens. Longer inputs may need more GPU memory.

For long recordings, review line timings in **Analyzer** and approve accurate lines. Studio can split matching audio and lyrics into clips in the run folder, keeping each track’s training or validation assignment. Unaligned LM excerpts omit lyrics. For lyrics exceeding a hard text limit, review the timing or explicitly enable **Omit oversized lyrics if alignment is unavailable**. The original dataset stays intact.

## Your first run

1. In **Datasets**, import audio you have permission to use. Check each caption and lyric, using `[Instrumental]` for tracks without vocals. Set aside a validation track if possible. Keep at least one training track.
2. In **Training**, start with one tokenizer and a short LM run. Choose a distinctive trigger and include it when generating.
3. With the GPU idle, run the **benchmark**. It times real training steps with full and adaptive gradient checkpointing. Apply the recommendation to your matching configuration. It checks speed and loss consistency. It cannot predict vocal quality or pick a learning rate.
4. Review the job list before submitting. Follow **Monitor** and find your outputs in **Library**. Keep the same seed and lyrics when comparing adapters.

![Dataset editor](docs/dataset.png)

![Reviewing the training queue](docs/queue.png)

## Generate and share settings

Choose a **Genre preset** such as Rap or Reggae to set an editable BPM and key. **Custom** lets you set your own.

Use **Auto duration** to estimate song length from lyrics and pace. Timing varies by performance. For long prompts, **Split into separate songs** queues independent parts, each with its own performance.

**Export settings** and **Import settings** work on Generate and Training. The JSON files reference local models by name. Weights, audio and training datasets stay local. Song text, sample text and trigger phrases are optional. Review the file for identifying model names before sharing.

![Song editor and model choices](docs/generate.png)

Hover over a setting or tap **?** for help. Choose one **LM LoRA** and one **DiT model / merged LoRA** independently. The summary shows both active choices.

Enter an optional **Song title** in **Generate** or rename an existing song in **Library**. Downloads use the title. Select **Save MP3 too** to keep a 320 kbps MP3 alongside each WAV, including Hissyfilter versions. Download either format from **Library**.

Songs and training runs share a GPU queue. **Monitor** shows the active job, waiting order, and history. Move a waiting song up or remove it. **Hold next job** lets the current job finish.

![Song queue in Monitor](docs/gpu-queue.png)

**Generate** and **Monitor** show elapsed time, token speed, progress and an estimated finish time. Studio learns stage timings from up to eight recent local renders. On a first run it can estimate the music stage before it has enough data for a whole-song estimate. Hissyfilter shows its own progress after the WAV is saved.

![Generation progress in Monitor](docs/render-progress.png)

## Optional tools

Open **Settings** in Studio and choose the tools you want. Downloads run one at a time while the training queue is idle. No extra scripts or restart are needed.

- **[MS2](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder)** (164 MB) is an alternative to AceSpec V2. In **Training**, select DiT or Both, then choose the latent encoder. Each encoder has a separate cache. Existing adapters stay unchanged.
- **[Luni Studio](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio)** (263 MB) adds SpecEncoder 4096 for DiT training and SpecRefiner for high-frequency filtering. Choose a filter in **Generate** or **Library** to keep a separate copy. Includes [pinned upstream Python code](https://github.com/LumiWasTaken/ACE-Music-V1-Flash/tree/73122164f13e604d26b23786e56cd75ad4600e66/acemusic/studio) verified by SHA-256.
- **[LvW Music f4](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4)** (5.88 GB) is a preview renderer. Select it under **DiT model / merged LoRA** to use four Euler steps. You can keep your LM LoRA. Switch back to your merged DiT for a full comparison.
- **[King Balance](https://huggingface.co/longyu1315/king-balance-preview)** and **[King Diverse](https://huggingface.co/longyu1315/king-diverse-preview)** (3.9 GB each) are optional language models for generation. In **Generate**, choose a base LM, an optional LM LoRA and your audio renderer. King disables ABC. Training still uses Flash. Keep Studio and its models on one drive that supports hard links, such as NTFS.
- **[Hissyfilter](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter)** (1 MB) is off by default. In **Generate**, choose a strength to save a second WAV. In **Library**, create versions from the original 48 kHz stereo WAV and switch between them at the same playback position. Try 0.5× for a gentle correction or 1.0× to start. 1.5× is stronger.

Both downloads are for research and learning under the [ACE Music](https://acemusic.ai) v1 Flash community terms. Studio verifies the pinned files and uses FP32 on older NVIDIA cards without native BF16 support.

- **Stem separation** downloads BS-RoFormer and HDemucs (about 1 GB).
- **Vocal analysis** adds lyric alignment and voice grouping (about 1.3 GB plus stems).
- **Score extraction** adds SheetSage2-Refined (about 3 GB). Its weights are for **non-commercial use only**. This fork also adds **Cover Mode** support built around the SheetSage2 workflow.
- **Automatic captions** downloads the ACE-Step captioner separately (about 7.5 GB).

![Optional downloads in Settings](docs/components.png)

Local datasets live in `studio/library`, runs in `projects`, and diagnostics in `logs`. Back these up before moving your installation.

## Credits and terms

Uses a modified backend from [Lucere AFV1 Trainer](https://github.com/Estylon/Lucere-AFV1-Trainer) at `5c7dc1c9bd11bce4d24e563d6e7f182fdd4453db`. See its [Apache license](trainer-v4/LICENSE) and [original notices](trainer-v4/NOTICE). The upstream React frontend is not bundled. UI assets include [Inter](licenses/Inter.txt) and [Lucide](licenses/Lucide.txt).

Review the [ACE Music v1 Flash model terms](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) before downloading, training or distributing derivatives. Models and optional components have separate terms. No weights or recordings are bundled.

Fork maintained by [kenna36](https://github.com/kenna36).