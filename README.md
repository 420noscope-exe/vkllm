# vkllm

Run large language models on **any Vulkan GPU** (AMD, Intel, NVIDIA), and pool
GPUs of different vendors into one model, with no CUDA, ROCm, PyTorch or
vendor SDKs. Written in Rust on top of [ash](https://github.com/ash-rs/ash).
It downloads models straight from Ollama's registry and **Hugging Face**, and
serves **Ollama's HTTP API** (plus the OpenAI-compatible routes), so it can
replace Ollama in front of existing clients.

![The desktop app's Chat tab: a picture of a crab carved from glowing violet ice on a frozen lake under the northern lights, made by Z-Image-Turbo](docs/vkllm-ui.png)

*The [desktop app](#desktop-ui), `vkllm-ui`, after generating a picture with
Z-Image-Turbo.*

Status: working on Linux (AMD iGPU via RADV, lavapipe) and Windows (four
NVIDIA GTX 10/16-series GPUs pooled). macOS is not a target.

## Quick start

```bash
cargo build --release
./target/release/vkllm devices                 # what Vulkan can see
./target/release/vkllm pull qwen2.5:0.5b       # from Ollama's registry
./target/release/vkllm run qwen2.5:0.5b        # interactive chat
./target/release/vkllm run hf.co/bartowski/SmolLM2-135M-Instruct-GGUF   # a model from Hugging Face
./target/release/vkllm serve                   # Ollama API on 127.0.0.1:11434
```

Build needs only Rust (1.88+). Shaders are WGSL compiled to SPIR-V by
[naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga) at build time, so no
shader compiler or Vulkan SDK is required. At runtime you need a Vulkan 1.1+
driver (Mesa RADV/ANV/NVK, AMD, NVIDIA or Intel drivers).

If vkllm crashes or does something wrong, please [report
it](#reporting-a-problem): it keeps a log that shows what happened.

## Models from Hugging Face

vkllm finally has Hugging Face support: name a repository that holds GGUF files,
or paste its link, in `vkllm pull`, `vkllm run`, the desktop app or the API, and
vkllm downloads the model and runs it.

```bash
vkllm pull hf.co/unsloth/Qwen3.5-0.8B-GGUF              # Q4_K_M, or another if there is none
vkllm pull hf.co/unsloth/Qwen3.5-0.8B-GGUF:Q8_0         # a certain quantization
vkllm pull --list hf.co/unsloth/Qwen3.5-0.8B-GGUF       # which there are, with their sizes
vkllm pull https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF   # a link from the browser
```

* It works for the [architectures and weight formats](#models-and-formats) vkllm
  runs, which is far from everything on Hugging Face. vkllm reads the start of
  the model file first and says so before a long download, not after it.
* A repository's vision projector is downloaded with the model. Models split
  into several files work too. A draft model isn't downloaded along.
* Downloads resume where they stopped, are checked against the SHA-256 Hugging
  Face gives, and don't start when the drive has too little room.
* Gated and private repositories need an access token: accept the model's terms
  on its page, then log in once with Hugging Face's `hf auth login`, or set
  `$HF_TOKEN`. vkllm sends the token to huggingface.co only, and only when a
  repository asks for it. It never saves or shows it.

A GGUF file you already have joins the model list with `vkllm link <name>
<file.gguf>`, or with **Add GGUF file…** in the desktop app. The
[reference](docs/reference.md#models-from-hugging-face) has the details.

## Choosing devices

`vkllm devices` lists every device with its index, type, vendor, free and total
VRAM, driver and (with `-v`) memory heaps, subgroup size and limits:

```
#   NAME                                         TYPE       VENDOR   VRAM free / total  DRIVER
0   AMD Radeon Graphics (RADV RENOIR)            integrated AMD        2.9 GB / 3.4 GB  radv Mesa 26.1.6
1   llvmpipe (LLVM 20.1.2, 256 bits)             cpu        Mesa       2.9 GB / 6.0 GB  llvmpipe Mesa 26.1.6
```

Every command that loads a model takes `--gpu` / `-g`:

| spec | meaning |
|---|---|
| `auto` (default) | every usable GPU (CPU drivers like lavapipe excluded) |
| `0`, `0,2` | device indices |
| `nvidia`, `amd`, `intel` | every device of that vendor |
| `4090`, `"arc a770"` | name substring |
| `6d657361-…` | UUID prefix (stable across reboots and reordering) |
| `cpu` | CPU Vulkan drivers (useful for testing) |
| `all` | every GPU |

With several devices the model is split by layers. The devices run one after
another, so more cards mostly add hand-offs, except on long prompts, which
they work on at once. By default (`--placement auto`) vkllm predicts a typical
request (a 2,000-token prompt and 200 generated tokens) on every set of the
selected devices that holds the model, from each card's measured speeds and a
timing of the model's own layers (both measured once and cached), and uses
the fastest set; a set with fewer cards wins only when it is within 3% of
it, too close for the prediction to tell apart.
`--placement fewest` uses as few cards as hold the model; `--placement
legacy` fills the cards that read fastest first, as older versions did.
`vkllm place <model>` shows every set it considered, with predicted speeds
and why it lost, without loading the model. `--split 3,1` sets the shares
explicitly instead (same order as `--gpu`). For the server, `VKLLM_DEVICES`,
`VKLLM_SPLIT` and `VKLLM_PLACEMENT` provide the same defaults:

```bash
vkllm run llama3.2:1b --gpu nvidia,amd --split 2,1
vkllm place qwen3-coder:30b --gpu all
VKLLM_DEVICES=0,1 vkllm serve
```

How pooling works: each device holds a contiguous range of layers and their KV
cache. A step runs device 0's layers, hands the hidden state (n_tokens ×
n_embd floats, a few KB per token) to the next device through host memory, and
so on. No peer-to-peer or vendor interop is needed, so any mix of vendors works.
With the default context (chosen by VRAM, like Ollama), a model whose KV
cache wouldn't fit gets a smaller context instead (not below 4,096 tokens),
with a note. Weights, KV cache or scratch that still don't fit in VRAM go to
system memory (still computed on the GPU, but much slower), with a warning;
`serve --no-host-memory` turns that off.

### Models larger than VRAM

A mixture-of-experts model that doesn't fit in VRAM is read from disk while it
runs: what every token needs stays on the GPUs, and the experts a token is
routed to are read as they are needed, with the popular ones cached in the VRAM
and system memory left over. That is how Amazon Ergo (a 368 GB file) runs on
two 24 GB cards and 32 GB of system memory:

```bash
vkllm run /mnt/ergo/Ergo-IQ2_XXS-Q2_K.gguf
vkllm link ergo /mnt/ergo/Ergo-IQ2_XXS-Q2_K.gguf   # now `run ergo`, the server and the UI find it too
```

It is as fast as the drive: an Ergo token needs 9.9 GB of experts, less what is
cached. From a drive that reads 350 MB/s that is about 12 seconds per token, so
a fast NVMe drive makes the difference. `--stream-mirror <copy>` reads from a
copy on a second drive at the same time. `--stream-ram` and `--stream-vram`
limit the caches, and `--stream-experts off` puts what doesn't fit in system
memory instead. Ergo's draft model works (`--draft <file>`), but makes nothing
faster while experts come from a drive. The
[reference](docs/reference.md#experts-streamed-from-disk) has the details.

## Commands

This is a summary. Every flag, environment variable and config key, and how
device selection, layer splitting, memory, the kernels and benchmarking work,
is in [docs/reference.md](docs/reference.md).

| command | |
|---|---|
| `devices [-v] [--measure]` | list Vulkan devices, with the speeds automatic placement measured (`--measure` measures again) |
| `place <model>` | where a model's layers would go on the selected devices, every candidate with predicted speeds, without loading it |
| `pull <model>` | download from Ollama's registry (`qwen2.5:0.5b`, `user/model:tag`) or [Hugging Face](#models-from-hugging-face) (`hf.co/org/repo:Q4_K_M`, or a link); resumes and verifies sha256. `--list` shows a Hugging Face repository's quantizations |
| `list` | downloaded models, with their architecture (`*` marks ones not supported yet) |
| `run <model> [prompt]` | chat (or one prompt); `--system`, `--raw`, `--think true\|false\|low\|medium\|high`, `--temperature`, `--seed`, `-n`, `--ctx`, `-v` timings, `--profile` per-kernel GPU time (`VKLLM_DEBUG_PROMPT=1` prints the rendered prompt), `--image photo.jpg` (models that [take images](#asking-about-images); `--audio speech.wav` for those that [take audio](#asking-about-audio)). Image models: `--width`, `--height`, `--steps`, `--seed`, `-o file.png` (`VKLLM_IMAGE_SYNC=1` waits for each piece of GPU work, prints the slowest per stage and names the stage that fails) |
| `serve` | Ollama-compatible server (`--host`, `--ctx`, `--batch`, `--keep-alive`, `--max-models`, `--gpu`, `--split`, `--placement`, `--no-host-memory`) |
| `bench <model>` | prompt-processing and generation speed (best/median of `-r` runs) |
| `inspect <model\|file.gguf> [--tensors]` | GGUF metadata and tensor types |
| `link <name> <file.gguf>` | give a GGUF file kept elsewhere (or the first of a split model's files) a name in the model store, without copying it (`--draft`, `--projector`, `--digest`) |
| `rm`, `cp` | delete / copy models |
| `config [models <DIR>... \| models --reset]` | show or change where models are stored |
| `logs` | where the logs for [bug reports](#reporting-a-problem) are, and how each run ended |

All commands accept `--models <DIR>` to use other model directories for that run.

`run` and `serve` accept `--validate` to run under the Khronos validation layer.
`run`, `bench` and `serve` take `--gpu`/`-g`, `--split`, `--placement`, `--batch`
and the `--stream-…` flags for [models larger than VRAM](#models-larger-than-vram).

### Desktop UI

`vkllm-ui` (built next to `vkllm`) is a small window for everything above.
Its sidebar has four tabs and shows whether a server answers, with its version
and address:

* **Devices**: tick the GPUs to use, enter split shares (or leave them empty
  and choose the placement: `auto`, `fewest` or `legacy`), measure each
  device's speed, and save them as the defaults that `vkllm serve` and
  `vkllm run` use.
* **Server**: start and stop `vkllm serve` (address, context length,
  keep-alive, models at once) and watch what it prints. **Open log folder**
  shows the log files for [bug reports](#reporting-a-problem).
* **Models**: choose the model folders (where models are read from and
  which one downloads go to; read-only drives work), list and delete models,
  pull them from Ollama's registry or [Hugging Face](#models-from-hugging-face)
  (with a list of the quantizations to choose from), and add a GGUF file
  that is already on the computer (**Add GGUF file…**: browse to it, name it).
* **Chat**: talk to a model through the running server, or generate images
  with an image model (size and steps next to the model picker).

The status bar says what happened last; a failure shows in a banner across the
top until you dismiss it. If the server crashes, the banner says so and where
its log is. **Source code (AGPL-3.0)** in the status bar opens
vkllm's source code in the browser.

The server runs as a child process, so stopping it (or closing the window)
frees all of its GPU memory. The saved defaults live in the config file
(`vkllm config` shows where); flags and environment variables still win.

### Image generation

Ollama's image generation models work too: FLUX.2 [klein]
(`x/flux2-klein:4b`) and Z-Image-Turbo (`x/z-image-turbo`):

```bash
vkllm run x/flux2-klein:4b "a corgi wearing sunglasses on a beach" --width 768 --height 512 -o corgi.png
vkllm run x/z-image-turbo "a lighthouse on a cliff at sunset, oil painting" -o lighthouse.png
curl http://localhost:11434/api/generate -d '{"model": "x/z-image-turbo", "prompt": "a lighthouse at sunset", "width": 1024, "height": 768}'
```

The API follows Ollama's: `width`, `height` and `steps` (default 1024×1024 and
the model's step count, 4 for FLUX.2 [klein], 9 for Z-Image-Turbo) in the
request, `completed`/`total` progress while streaming, and the PNG
base64-encoded in `image` (in `message.images` on `/api/chat`). FLUX.2 runs on
one device (the first of `--gpu`, else the GPU with the most free memory) with
4-bit weights. Z-Image-Turbo keeps Ollama's 8-bit weights exactly (vkllm's
`Q8_A` format) and needs about 12 GB, so it is placed across GPUs like an LLM:
text encoder, then transformer layers, then VAE, each GPU filled to 85% of its
free memory, the hidden state handed over once per step. Both decode large
images in overlapping 512-pixel tiles so memory stays flat. In the server, an
image model has the GPUs to itself: other models are unloaded first, and it is
when another one loads. Details:
[docs/reference.md](docs/reference.md#image-generation).

### Asking about images

These models answer questions about pictures (PNG, JPEG or WebP):

| model | tags | encoder |
|---|---|---|
| Qwen 3.5 and 3.6 | `qwen3.5:*`, `qwen3.6:27b`, `qwen3.6:35b` | projector beside the model |
| Qwen 4 | `qwen4:35b-a3b` | projector beside the model |
| Gemma 4 | `gemma4:e4b`, `gemma4:12b`, `gemma4:26b`, `gemma4:31b` | projector beside the model |
| Gemma 3 | `gemma3:4b` | projector beside the model |
| LLaVA | `llava:13b` | projector beside the model |
| Inkling 2 Mini | `inkling-2-mini` | projector beside the model |
| Llama 3.2 Vision | `llama3.2-vision:11b` | in the model file |

These are the tags checked; gemma3:12b and 27b carry the same kind of
projector as 4b, and other LLaVA 1.5-style projectors (a two-layer MLP after
CLIP) load the same way.

```bash
vkllm run qwen3.6:35b "What is in this picture?" --image photo.jpg
curl http://localhost:11434/api/chat -d '{"model": "gemma4:26b", "messages": [{"role": "user", "content": "What is in this picture?", "images": ["<base64>"]}]}'
```

The API follows Ollama's: base64 `images` on a chat message or on
`/api/generate`, and OpenAI `image_url` parts with `data:` URLs. Every model
here takes any number of images, anywhere in the conversation. Each image is
encoded once and its result stays cached while the chat keeps sending it.

* **Models with a projector**: Ollama keeps the image encoder (the vision
  projector) beside the model, and vkllm loads it with the model
  (`VKLLM_VISION=0` leaves it out to save its VRAM: 0.2 to 1.2 GB of
  weights plus the encoder's working memory). Each
  image becomes a run of tokens in the prompt, as in llama.cpp, which
  Ollama runs: up to 4096 for Qwen (a 500×375 photo: 192), 70 to 280 for
  Gemma 4, 256 for Gemma 3, 576 for LLaVA and up to 1024 for Inkling 2 (a
  500×375 photo: 130). Outputs match llama.cpp's
  (encoder results and greedy answers). Details:
  [docs/reference.md](docs/reference.md#images-through-a-vision-projector).
* **Llama 3.2 Vision** reads images through cross-attention layers: the
  text after an image sees that image, up to the next one; images in a
  row are seen together, as one unordered set (`VKLLM_CROSS_IMAGES`, 2 by
  default, sets how many fit in a row). Its encoder takes about 10 s per image on a GTX 1660
  SUPER. Details: [docs/reference.md](docs/reference.md#llama-32-vision).

### Asking about audio

Gemma 4 E4B (`gemma4:e4b`; E2B, not tried, has the same kind of projector)
also listens: its projector holds an audio encoder beside the image encoder, and
`/api/show` lists the `audio` capability. Ask it to transcribe, translate or
answer questions about speech in WAV, MP3 or FLAC files (any sample rate,
mono or stereo):

```bash
vkllm run gemma4:e4b "Transcribe this audio." --audio speech.wav
curl http://localhost:11434/api/chat -d '{"model": "gemma4:e4b", "messages": [{"role": "user", "content": "Transcribe this audio.", "images": ["<base64 WAV>"]}]}'
```

As in Ollama, sound files go in the same `images` field as pictures (told
apart by their first bytes, so one message can carry both); the
OpenAI-compatible API takes `input_audio` parts. Audio is decoded to 16 kHz
mono as llama.cpp does, cut into 30-second segments, and each second becomes
25 tokens (a 30-second clip: 750). vkllm's decoding gives llama.cpp's
samples, and its encoder and transcripts match llama.cpp's. The encoder takes
0.2 s per 30 seconds of audio on a Tesla P40. Details:
[docs/reference.md](docs/reference.md#gemma-4-audio).

### Model storage

Models are stored in Ollama's on-disk layout (`manifests/` + `blobs/`), so an
existing Ollama model folder works as-is, including one on another drive:

```bash
vkllm config models D:\ollama\models            # save it (Windows example)
vkllm config models /mnt/big/ollama ~/.local/share/vkllm/models   # several
vkllm config                                     # show what is in effect
vkllm config models --reset                      # back to the default
vkllm --models E:\models list                    # just for one command (works with serve too)
```

The first directory receives downloads; the others are only read (so `rm`
won't delete from them). Any of them may be on a read-only drive: models there
run normally, and only `pull`, `cp` and `rm` need the first one to be writable
(they explain what to do if it isn't; see
[Read-only model folders](docs/reference.md#read-only-model-folders)).
`vkllm-ui` shows and changes the same list in its Models tab (**Model
folders**: Add or Browse…, Use for downloads, Remove). You can point at the store itself, at Ollama's
`.ollama` folder, or at its `blobs`/`manifests` folder. Precedence:
`--models`, then `$VKLLM_MODELS` (a path list, `;`-separated on Windows and
`:` elsewhere), then the saved setting, then the default
(`~/.local/share/vkllm/models`, `%LOCALAPPDATA%\vkllm\models` on Windows).
Settings live in `~/.config/vkllm/config.json` (`%APPDATA%\vkllm\config.json`
on Windows; `$VKLLM_CONFIG` overrides the location).

Ollama's own stores (`$OLLAMA_MODELS`, `~/.ollama/models`,
`/usr/share/ollama/.ollama/models`) are always searched read-only as well, so
models Ollama downloaded are found without downloading again. Loose `.gguf`
files (not in Ollama's layout) don't appear in `list`, but run directly by path:
`vkllm run D:\models\some-model.gguf`. `vkllm link <name> <file.gguf>`, or
**Add GGUF file…** in `vkllm-ui`, gives one a name, without copying it, for the
server and the app to use.

## Reporting a problem

Every run of vkllm (the command line, the server and the desktop app) writes a
log file, so that a crash can be looked into afterwards. If something goes
wrong:

1. **Find the log.** The folder is

   | | |
   |---|---|
   | Windows | `%LOCALAPPDATA%\vkllm\logs` (paste that into the address bar of the File Explorer) |
   | Linux | `~/.local/state/vkllm/logs` (in most file managers, Ctrl+L lets you type it) |

   In the desktop app, **Open log folder** on the Server tab opens it. On the
   command line, `vkllm logs` lists the logs and how each run ended, and a run
   that crashes or fails prints where its log is. Names hold the time the run
   started (in UTC) and what ran, such as
   `vkllm-20261229-181823-serve-4242.log`. The desktop app's server has a log of
   its own: if the server stopped, take the one with `serve` in its name; if the
   window itself disappeared, the one with `ui`.
2. **Look it over.** Issues are public. The log holds the version, the command
   with its options, your system, memory and graphics cards with their drivers,
   the names of the models and the folders they are in, what was loaded where,
   and errors. Your prompts, the replies, images and keys are **not** in it, and
   your home folder, user name and network addresses are replaced.
3. **[Open an issue](https://github.com/420noscope-exe/vkllm/issues/new/choose)**
   (you need a free GitHub account), choose **Report a problem**, say what you
   did and what happened, and drag the log file into the box for it.

If the whole computer froze or restarted, the log's last lines may be missing.
Load the same model once more with `VKLLM_LOAD_TRACE` set, which notes every
step of loading it on the disk before the step is taken, and attach that file
too (it holds sizes and the names of devices and tensors, nothing of yours):

```bash
VKLLM_LOAD_TRACE=trace.txt vkllm run <model> Hello                  # Linux
$env:VKLLM_LOAD_TRACE="trace.txt"; .\vkllm run <model> Hello        # Windows (PowerShell)
```

The ten newest logs are kept, and up to ten older ones with a crash in them.
`VKLLM_LOGS=<folder>` puts them elsewhere, and `VKLLM_LOGS=0` turns them off.
[Logs and crash reports](docs/reference.md#logs-and-crash-reports) has the
details.

## Ollama API compatibility

`vkllm serve` listens on `$OLLAMA_HOST` (default `127.0.0.1:11434`) and honours
`OLLAMA_CONTEXT_LENGTH`, `OLLAMA_KEEP_ALIVE`, `OLLAMA_MAX_LOADED_MODELS` and
`OLLAMA_ORIGINS`. It reports Ollama version 0.12.6.

| endpoint | status |
|---|---|
| `GET /`, `GET /api/version` | ✓ (`/api/version` also has `vkllm`, its own version, `license` and `source`, the source code URL) |
| `POST /api/generate` | ✓ streaming and not, `system`, `raw`, `context`, `suffix` (fill-in-the-middle for models with FIM tokens), `template` (classic Go templates: `.System` `.Prompt` `.Response` `.Suffix`, `if/else`), `options`, `keep_alive`, `think`, `format`, `images` ([models with vision](#asking-about-images), and sound files for [models with audio](#asking-about-audio)) |
| `POST /api/chat` | ✓ streaming and not, `tools` → `tool_calls`, `think` → `message.thinking`, `format`, `options`, `keep_alive`, `message.images` ([models with vision](#asking-about-images), and sound files for [models with audio](#asking-about-audio)) |
| `POST /api/embed`, `POST /api/embeddings` | ✓ mean pooling of the final hidden states (`embed` L2-normalises like Ollama; `truncate`, `dimensions`) |
| `GET /api/tags`, `POST /api/show`, `GET /api/ps` | ✓ with details, `model_info` from GGUF, capabilities (`completion`, `tools`, `thinking`, `insert`, `vision`, `audio`), parameters, modelfile |
| `POST /api/pull` | ✓ streamed progress; Ollama's registry and [Hugging Face](#models-from-hugging-face) (`hf.co/org/repo:Q4_K_M`) |
| `POST /api/create` | ✓ from an existing model (`from`) or uploaded GGUF (`files`), with `template`, `system`, `parameters`, `messages`, `license` |
| `POST /api/copy`, `DELETE /api/delete` | ✓ |
| `HEAD/POST /api/blobs/:digest` | ✓ (uploads stream to disk and are sha256-checked) |
| `POST /api/push` | ✗ returns 501 |
| `POST /v1/chat/completions` | ✓ streaming (SSE, `stream_options.include_usage`), tools, `response_format`, `reasoning_effort`, `image_url` parts as `data:` URLs ([models with vision](#asking-about-images)), `input_audio` parts ([models with audio](#asking-about-audio)) |
| `POST /v1/completions`, `POST /v1/embeddings`, `GET /v1/models[/:id]` | ✓ |

Prompts are built the way Ollama builds them: the model's Ollama template (Go
`text/template`, run by our own interpreter with Ollama's data model and
functions) wins, then the Jinja template embedded in the GGUF, then ChatML.
Like current Ollama, vkllm prefers the GGUF's template where it can do more
than the Ollama one and vkllm has a parser for its output: so far
MiniCPM5's (see the
[reference](docs/reference.md#minicpm5)). Jinja templates get Python's
`tojson` (`ensure_ascii`, `indent`, `separators`, `sort_keys`) and tools in
Ollama's key order.

Behaviour follows Ollama: several models can be loaded and answer [at the same
time](#several-models-at-once), each one request at a time (others queue), a model
stays loaded for `keep_alive` (default 5m; `0` unloads immediately, negative
keeps it forever), an empty prompt just loads or unloads, KV-cache prefixes are
reused between requests (up to 4 earlier caches of 256+ tokens are kept aside,
in VRAM or else free system memory, so a long chat survives Open WebUI's title, tag
and follow-up requests in between), and a model created from another one with the same
weights reuses the loaded GPU copy.

The context length (`num_ctx`, `--ctx`, `OLLAMA_CONTEXT_LENGTH`) defaults, like
Ollama's, to the total VRAM of the devices in use: 4K tokens under 24 GiB, 32K
under 48 GiB, 256K above (never more than the model was trained for). Clients
such as Open WebUI attach long tool lists to every chat, so a 4K context fills
quickly. A prompt longer than the context keeps its start and end; when
generation fills the context, the first `num_keep` tokens stay, the older half
of the rest is dropped and generation continues (Ollama's context shift).

### Several models at once

The server keeps several models loaded and answers on all of them at the same
time, for example an orchestrator and the agent model it calls. By default it
finds out by itself: a second model is loaded beside the first if it fits in
the VRAM that is left, and when two models keep taking each other's place, each
is loaded for its share of the VRAM instead. If you know how many you want, say
so, and they share from the first load on:

```sh
vkllm serve --max-models 2
```

Each model then goes onto GPUs of its own where it can, so that they don't slow
each other down, with a shorter automatic context than a model alone gets
(32K tokens each for two models on 48 to 95 GiB; `num_ctx` and `--ctx` still
set any other). When a model doesn't fit beside the others, the one used least
recently is unloaded. `--max-models 1` keeps one model at a time. `/api/ps`
lists what is loaded. Details:
[docs/reference.md](docs/reference.md#several-models-at-once).

### Known gaps

* **Images**: the models in [Asking about images](#asking-about-images)
  take them; others with vision in Ollama (MiniCPM-V, Qwen3-VL) answer
  requests with images with an error, and remote image URLs (OpenAI
  `image_url` that isn't a `data:` URL) are refused.
* **Audio**: only Gemma 4 E2B and E4B take it (gemma4:12b's encoder-free
  audio input is not supported yet), and `/v1/audio/transcriptions` is not
  served yet: ask for a transcript in a chat instead.
* **`format` with a JSON schema** is constrained to valid JSON only; the schema
  itself is not yet enforced (`"json"` is exact).
* `options` that only make sense for llama.cpp (`num_gpu`, `num_thread`,
  `use_mmap`, …) are ignored; `num_ctx`, `num_batch` and
  `draft_num_predict` (the most tokens drafted per speculative-decoding
  round; vkllm picks each round's count up to it, see the
  [reference](docs/reference.md#draft-length)) are honoured.
* Embedding-specific architectures (BERT, nomic-bert) are not supported yet.

## Models and formats

Architectures: **llama** (Llama 1-3.x, Mistral, TinyLlama, SmolLM; LLaVA
with its CLIP projector, see [images](#asking-about-images); MiniCPM5 1B,
openbmb/minicpm5, with its own template's thinking and XML tool calls, see
the [reference](docs/reference.md#minicpm5)), **qwen2**
(Qwen 2/2.5, DeepSeek-R1 distills, with q/k/v biases), **qwen3** (dense, with
per-head q/k norms and thinking), **qwen3moe** (Qwen3-30B-A3B, Qwen3-Coder:
mixture of experts), **gpt-oss** (MXFP4 experts, attention sinks, alternating
128-token sliding windows, YaRN, harmony output with reasoning/answer/tool
channels), **gemma4** (the dense 12B and 31B: 1024-token sliding-window layers
with a global layer every sixth, whose heads are 512 wide and whose values are
the keys; post-attention/FFN norms, GELU, logit softcap, thinking and tool-call
channels; the 26B mixture of experts, with a dense MLP beside 128 experts;
speculative decoding with the bundled draft model, see the
[reference](docs/reference.md#speculative-decoding-with-gemma-4s-draft-model);
images through the vision projector beside the model; E2B and E4B: per-layer
embeddings, last layers that reuse earlier layers' key/value caches, images
and audio through the projector beside the model), **gemma3**
(270M to 27B: five 512- or 1024-token sliding-window layers per
global one, each kind with its own RoPE base, linear rope scaling on the
global layers only, q/k norms, post-attention/FFN norms, GELU; images on 4B
and up through the vision projector beside the model; see the
[reference](docs/reference.md#gemma-3)), **nemotron_h** and
**nemotron_h_moe** (NVIDIA Nemotron-H, e.g. nemotron-3-nano:4b,
nemotron-cascade-2:30b and nemotron-3.5-lightning: Mamba2 blocks with a
fixed-size recurrent state, attention blocks without positional encoding and
ReLU² FFN blocks, or 128 ReLU² experts with sigmoid routing and a shared
expert; thinking and Qwen3-Coder-style XML tool calls through ports of
Ollama's `nemotron-3-nano` and `nemotron-3.5-nano` renderers; Nemotron 3.5's
multi-token prediction head can draft tokens for speculative decoding
(opt-in with `VKLLM_DRAFT`); see the
[reference](docs/reference.md#nemotron-h-mamba2-hybrid) and
[multi-token prediction](docs/reference.md#multi-token-prediction-nemotron-35)), **qwen35** and
**qwen35moe** (Qwen 3.5 and 3.6, e.g. qwen3.5:0.8b, qwen3.6:27b and
qwen3.6:35b: Gated DeltaNet linear-attention layers with a fixed-size
recurrent state, gated attention every fourth layer, a SwiGLU MLP or 256
SwiGLU experts plus a sigmoid-gated shared expert; images through the
vision projector beside the model; the multi-token prediction head of
qwen3.6:27b and 35b drafts tokens for speculative decoding by default;
thinking and Qwen3-Coder-style XML tool calls through a port of Ollama's
`qwen3.5` renderer; see the [reference](docs/reference.md#qwen-35-and-36-gated-deltanet-hybrid),
[images](docs/reference.md#images-through-a-vision-projector) and
[multi-token prediction](docs/reference.md#multi-token-prediction-qwen-35-and-36)), **qwen4exp**
(Qwen 4, e.g. qwen4:35b-a3b: four hyper-connection residual streams, Gated
DeltaNet linear-attention layers with a fixed-size recurrent state, gated
attention every fourth layer with QSA block selection past 2048 tokens,
256 SwiGLU experts plus a shared expert, and an Engram n-gram table read
from the memory-mapped file on the host; images through the vision
projector beside the model; the multi-token prediction block is not loaded; thinking with reasoning effort and
Qwen3-Coder-style XML tool calls through a port of Ollama's `qwen4`
renderer; see the [reference](docs/reference.md#qwen-4-hyper-connections-gated-deltanet-qsa-engram)), **inkling2_loop**
(Inkling 2 Mini, inkling-2-mini: 24 layers whose middle 12 run three times,
depth mixing over earlier block outputs in place of a plain residual
stream, attention without positional encoding but with a learned
relative-position bias, sinks and a sigmoid output gate, short
convolutions, 1024-token sliding windows with a full-attention layer every
sixth, 8 of 128 experts in IQ4_NL; images through the vision projector
beside the model; the bundled DSpark draft model drafts tokens for
speculative decoding; thinking with effort levels and JSON tool calls
through ports of Ollama's `inkling2` renderer and parser; see the
[reference](docs/reference.md#inkling-2-mini)), **ergo** (Amazon Ergo: 64
layers with 8 of 256 experts per token and a shared one, sliding-window
layers with a full-attention layer every fourth, norms on both sides of every
sub-block; from the GGUF file, in llama.cpp's and antirez's conversions;
its experts are [read from disk](#models-larger-than-vram) as they are needed; speculative
decoding with its DSpark draft model; thinking and tool calls; see the
[reference](docs/reference.md#amazon-ergo)), **mllama** (Llama
3.2 Vision 11B: Llama 3.1's text layers with gated cross-attention layers
reading an image encoder's states, any number of images; the 32+8-layer encoder with Meta's tiling
of up to four 560-pixel tiles runs on the GPU; see the
[reference](docs/reference.md#llama-32-vision)). Tied embeddings, llama3
and proportional rope frequency factors, linear and YaRN rope scaling,
GQA/MQA, partial rotary and per-layer head shapes are handled.

Weight formats with GPU kernels: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ4_NL, IQ4_XS, MXFP4, NVFP4 (all Ollama
`Q*_K_M/S`, `Q4_0`, `Q8_0`, `F16` and gpt-oss tags, inkling-2-mini's IQ4_NL
and Ergo's IQ2_XXS experts), plus vkllm's own Q8_A for image models' MLX 8-bit
weights. Other IQ* formats (IQ1, IQ2_XS, IQ3) are not supported yet.
Models split into several GGUF files (`…-00001-of-00007.gguf`) load from the
first one, and `pull` (from Hugging Face and Ollama's registry) and `link` take
them as one model.

qwen3moe, gpt-oss, gemma3 and both Nemotron-H variants are checked against
the CPU reference on their real weights (a few layers, see Testing).
gpt-oss:20b, qwen3-coder:30b (qwen3moe), gemma3:270m, nemotron-3-nano:4b and
nemotron-cascade-2:30b run end to end on the four-GPU Windows machine (see
[vkllm vs Ollama](#vkllm-vs-ollama)); gemma3 1B and 4B also on the Linux
laptop's Radeon iGPU. Both of Ollama's gpt-oss
conversions load: the current one (`gpt-oss`, llama.cpp layout) and the first
one (`gptoss`), whose weights are byte-identical but whose tensor names and
metadata differ (`engine/tests/gptoss_compat.rs` checks they give identical
results).

Tokenizers: byte-level BPE (`gpt2`: Llama 3, Qwen, SmolLM, Nemotron-H's
Tekken vocabulary, … with their pre-tokenizer rules), SentencePiece (`llama`:
Llama 2, Mistral, TinyLlama, Gemma 3, whose ordinary text matches llama.cpp's
Gemma 4 test vectors) and Gemma 4's SentencePiece-style BPE (`gemma4`, checked
against llama.cpp's test vectors).

## Performance

For four NVIDIA cards on Windows, side by side with Ollama, see
[vkllm vs Ollama](#vkllm-vs-ollama) below.

Measured with `vkllm bench -p 512 -n 64` on an AMD Ryzen 5 5500U (Vega 7 iGPU,
RADV, shared DDR4; ~19 GB/s usable GPU bandwidth). Best of several runs: this
laptop varies a lot run to run (DPM clocks, the desktop sharing the memory
bus).

| model | weights | prompt (pp512) | generation |
|---|---|---|---|
| smollm2:135m (F16) | 271 MB | 1030 tok/s | 54 tok/s |
| qwen2.5:0.5b (Q4_K_M) | 398 MB | 620 tok/s | 41.5 tok/s |
| qwen3:0.6b (Q4_K_M) | 523 MB | 247 tok/s | 34 tok/s |
| tinyllama 1.1B (Q4_0) | 638 MB | 210 tok/s | 27 tok/s |
| llama3.2:1b (Q8_0) | 1.3 GB | 158 tok/s | 13.5 tok/s |

Generation reads every weight once per token, so it is bound by memory
bandwidth: the matrix-vector kernels reach 17-19 GB/s here, which is this
machine's ceiling (`cargo test --release -p engine --test bandwidth -- --ignored
--nocapture` measures it). The prompt matmul reaches ~750 GFLOP/s (about half of
the iGPU's FP32 peak) on large shapes.

To see where generation time goes on your GPUs:

* `vkllm run <model> "<prompt>" -v --profile` prints the GPU time per generated
  token (averaged over the reply) per kernel and, with several GPUs, per device
  with its three slowest kernels, plus the host time per token (recording
  commands, waiting for the GPUs, the rest) (profiling puts a barrier between all
  dispatches, so it runs a little slower than normal);
  `VKLLM_PROFILE_SHAPES=1` also splits matrix products by shape;
* `cargo test --release -p engine --test bandwidth decode -- --ignored --nocapture`
  measures the matrix-vector kernels per weight format at gpt-oss-20b shapes
  (`VKLLM_TEST_DEVICE=<index>` picks the GPU), once per rows-per-subgroup
  variant. A format well below the others is limited by its decoding
  arithmetic or its input reads rather than by memory;
* each GPU's matrix-vector kernels compute 1, 2 or 4 rows per subgroup,
  picked per weight format when a model loads by timing all three on that
  GPU (the load line shows the formats using more than one, e.g.
  `gemv MXFP4=2`). More rows reuse each input load and keep more weight loads
  in flight, which helps GPUs that aren't limited by memory.
  `VKLLM_GEMV_ROWS=1|2|4` fixes the count for every format instead.

What the engine does for speed:

* weights stay in their quantized form on the GPU; each kernel dequantizes in
  registers (formats with unaligned blocks are repacked on upload without padding);
* Q4_K and Q6_K blocks are rewritten on upload with their scale products
  precomputed as f16 (11% and 7% more VRAM for those weights), so the decoder
  does no scale unpacking or multiplies: their matrix-vector kernels were
  limited by that arithmetic and got 9–14% faster
  ([details](docs/reference.md#weight-layouts-q4_k-q6_k-iq4_nl-iq2_xxs-nvfp4));
* decode uses a subgroup-per-row matrix-vector kernel with coalesced loads;
  prompts use a 128×128-tiled matmul with register prefetching, and short
  batches (up to 32 tokens, e.g. a new chat turn after the cached prefix) a
  128×32-tiled one, so they aren't padded to 128 tokens
  (`VKLLM_SMALL_MATMUL=<n>` moves the cut-off, 0 turns it off);
* on GPUs with hardware 8-bit dot products (NVIDIA Pascal and newer, see
  `vkllm devices -v`), prompt batches over Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K,
  Q6_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4 and Q8_A weights use 8-bit integer matmuls instead: the
  activations are quantized to int8 per 32 values (like llama.cpp's Q8_1) and
  the weights decoded to int8 sub-blocks (`VKLLM_INT8=0` turns this off, `=1`
  forces it where the dot product is only emulated, which is much slower).
  Mixture-of-experts layers multiply each expert with all of its tokens at
  once this way, instead of one token at a time (with the 256-token
  micro-batches below, qwen3-coder:30b pp512 260 → 559 tok/s, gpt-oss:20b
  212 → 628). When a model loads, both paths are timed
  on each GPU and the 8-bit one is kept only where it's faster; with its
  64 × 128 tiles (4 × 8 outputs per thread, to stay in a GTX 1070's
  registers) it is about twice as fast as float on both a GTX 1070 and a GTX
  1660 SUPER ([details](docs/reference.md#prompt-matmuls-large-small-and-8-bit)). Image generation keeps the float matmuls
  unless `VKLLM_INT8_IMAGES=1` (exactly `1`; any other value or unset is off)
  opts its transformer in; the 8-bit path must also be on for the device as
  above, so on GPUs that only emulate the dot product ("supported, not
  accelerated") it also needs `VKLLM_INT8=1`, and `VKLLM_INT8=0` overrides it.
  Emulated, images are ~8.4× slower (Renoir iGPU, 256², 4 steps). Quality was
  checked on 2026-11-29 against the float path: no visible regression (mean
  SSIM 0.92 over 8 seeded pairs);
* prompt attention reads the f16 KV cache directly in 64-query × 64-key
  register tiles with an online softmax, never writing a scores matrix
  (1.6–1.8× faster at 6,000 tokens on the test iGPU; `VKLLM_FLASH_ATTN=0` uses
  the three-kernel path); token generation does scores, softmax and values in
  one pass too ("flash decoding": the positions are split across ~64
  workgroups, whose partial results one small kernel merges), 1.4× faster
  generation at 4,000 tokens of context on the test iGPU
  (`VKLLM_FLASH_DECODE=0` uses the old kernels);
* the Q/K norms (Qwen3), RoPE and the KV-cache write run as one kernel per
  layer;
* barriers are inserted only where a dispatch depends on an earlier one, and
  descriptor sets are created once and reused (keyed by a buffer id that is
  never reused, since drivers recycle the handles of destroyed buffers);
* the token embedding stays on the host (one row per token, like llama.cpp),
  saving its VRAM; tied output weights are uploaded once, to the last device;
* the repetition penalties and top-k selection run on the GPU, so only the
  top-k candidates (not every logit) cross to the host per token; sampling
  needs all logits only with `top_k` 0 or above 256, or with JSON output;
* with several GPUs, each one's commands are recorded while the previous one
  computes, and a prompt longer than 128 tokens is cut into 128-token
  micro-batches (256 for mixture-of-experts models) pipelined across the
  GPUs, so all of them compute at once (`VKLLM_PIPELINE_CHUNK=<n>` changes
  the size, `0` turns it off). With the
  8-bit timing above, gemma4:31b on four GTX 10/16-series cards went from 25
  to 101 tok/s at pp512 and from 22 to 113 at pp2048 (219 at pp512 with the
  current 8-bit kernel);
* on Windows with NVIDIA, set NVIDIA Control Panel → Power management mode to
  "Prefer maximum performance" for multi-GPU runs. Otherwise each card drops
  to 500–900 MHz while it waits its turn, and gemma4:31b's GPU time per token
  is 209 ms instead of 132;
* pipelines are cached on disk (`~/.cache/vkllm`);
* long prompt batches are split into several queued submissions so no GPU job
  runs long enough to trip driver hang detection.

## vkllm vs Ollama

Measured on a Windows machine with four NVIDIA cards
([hardware below](#test-machine)), with every model installed in its
Ollama except the embedding model (mxbai-embed-large). Both engines got
identical requests through the Ollama API
([`tools/bench_vs_ollama.py`](tools/bench_vs_ollama.py)): a 530–630-token
prompt (a passage about lighthouses and a request for a long essay; the count
depends on the model's tokenizer and template), `num_ctx` 8192, 256 generated
tokens, a fixed seed and the model's default sampling, one warm-up request,
then the median of three runs. The speeds are each server's own
`prompt_eval` and `eval` timings: **pp** is prompt tokens per second, **tg**
generated tokens per second, the faster of each pair in bold. Each engine
chose its own GPUs, as it would for a user. Ollama 0.40.19 ran its CUDA 12
llama.cpp backend with flash attention on (2026-12-02); vkllm ran on
2026-12-03 with the build that made prompts faster (8-bit prompt kernels for
Pascal, mixture-of-experts prompts on the 8-bit path; in main since
2026-12-05).

| model | weights | GPUs used (Ollama / vkllm) | Ollama pp | vkllm pp | Ollama tg | vkllm tg |
|---|---|---|---|---|---|---|
| llama3.2:1b | Q8_0 | 1 / 1 | **3693** | 1831 | 78.8 | **158** |
| gemma3:270m | Q8_0 | 1 / 1 | 6120 | **7219** | 106 | **266** |
| nemotron-3-nano:4b | Q4_K_M | 1 / 1 | 591 | **781** | 39.6 | **63.8** |
| qwen2.5:7b | Q4_K_M | 1 / 2 | **520** | 343 | 26.0 | **41.9** |
| llama3.2-vision:11b | Q4_K_M | – / 2 | FAIL² | 425¹ | FAIL² | 33.4¹ |
| llava:13b (text only) | Q4_0 | 4 / 3 | 226 | **427** | 15.6 | **20.6** |
| deepseek-r1:14b | Q4_K_M | 4 / 2 | 149 | **267** | 12.3 | **19.0** |
| gpt-oss:20B | MXFP4 | 4 / 3 | 351 | **608** | 25.5 | **47.3** |
| gemma4:26b (MoE) | Q4_K_M | 4 / 4 | 120 | **467** | 8.9 | **37.9** |
| gemma4:26b, temperature 0 | | 4 / 4 | 120 | **448** | 8.7 | **27.9** |
| qwen3-coder:30b (MoE) | Q4_K_M | 4 / 4 | 379 | **577** | 24.8 | **47.6** |
| nemotron-cascade-2:30b (MoE) | Q4_K_M | 4 / 4 | 36.2 | **487** | 14.0³ | **46.1** |
| gemma4:31b | Q4_K_M | 4 / 4 | 22.3⁴ | **197** | 3.0⁴ | **8.3** |
| gemma4:31b, temperature 0 | | 4 / 4 | 22.3⁴ | **189** | 2.9⁴ | **6.4** |
| deepseek-r1:32b | Q4_K_M | 4 / 4 | 86.8 | **190** | 5.8 | **8.3** |

| image model, 1024×1024 | Ollama | vkllm |
|---|---|---|
| x/flux2-klein:4b, 4 steps | FAIL⁵ | 56.8 s per image (12.3 s per step), one GPU; first load 35 s |
| x/z-image-turbo, 9 steps | FAIL⁵ | 179 s per image (19.2 s per step), two GPUs; first load 57 s |

1. Text only, same settings. The image timings in this note are from the
   build that added Llama 3.2 Vision (2026-12-03); the image encoder doesn't
   use the kernels the prompt-speed change touched. With an image, the
   prompt also runs the image encoder. A 4-tile photo takes 10.0 s in the
   encoder on the GTX 1660 SUPER, plus 0.9 s for the cross-attention keys
   and values. Generation then runs at 26.6 tok/s, because every token also
   attends to the image's 6404 tokens. A follow-up question about the same
   image skips the encoder (0.4 s prompt).
2. Ollama 0.40.19 can't load it either: "unknown model architecture: 'mllama'".
3. Ollama keeps about 3 GB of the 26 GB it loads (weights and cache) in
   system memory; generation varied from 10.7 to 21 tok/s between runs.
4. At `num_ctx` 8192, Ollama fits 46 of gemma4:31b's 61 layers on the GPUs
   and runs the rest on the CPU. vkllm fits the whole model.
5. Ollama on Windows: "image generation models are not currently supported".

What the numbers show:

* vkllm generates faster on every model both engines ran: 1.3–2× on most,
  2.5× on gemma3:270m, 2.8× on gemma4:31b, 3.3× on nemotron-cascade-2:30b and
  4.3× on gemma4:26b.
* vkllm also processes prompts faster on every model spread over two or more
  of Ollama's cards, the mixture-of-experts models included (gpt-oss 1.7×,
  qwen3-coder 1.5×, gemma4:26b 3.9×, nemotron-cascade-2:30b 13×, of which
  Ollama keeps part in system memory, footnote 3), and on nemotron-3-nano:4b
  (1.3×) and gemma3:270m (1.2×): 10 of the 12 models both engines run.
  Ollama is still faster on llama3.2:1b (2.0×) and qwen2.5:7b (1.5×). Part
  of that is placement (below), and part is that a ~530-token prompt is a
  512-token batch plus a 16–20-token one, which costs nearly as much as 128
  tokens on vkllm.
* llama3.2-vision:11b, which Ollama can't load, generates 33.4 tok/s on text,
  since its 8 cross-attention layers cost nothing without an image; with an
  image, about 26.6 tok/s.
* The temperature-0 rows turn on vkllm's speculative decoding with Gemma 4's
  draft model (Ollama loads the draft model too). On this prose prompt it
  cost speed (26b 37.9 → 27.9 tok/s, 31b 8.3 → 6.4), unlike greedy code
  ([details](docs/reference.md#speculative-decoding-with-gemma-4s-draft-model)).
  The gap is wider than in the 2026-12-02 run (37.2 → 32.2 and 8.1 → 7.4)
  because speculative decoding got slower between the 2026-12-02 and
  2026-12-03 builds, not because of the prompt-speed change: gemma4:31b
  writes identical text in every build, and on 2026-12-04 a build without the
  change ran it at 5.7 tok/s, the same as with it.
* Gemma 4 thinks by default in Ollama but not in vkllm, so the texts differ;
  both still generate the same 256 tokens.
* The engines also place models differently: for one-card models Ollama took
  a GTX 1070 and vkllm the 1660 SUPER, which has faster memory (these runs
  predate automatic placement: vkllm then filled the card that read fastest
  first, what `--placement legacy` still does).

To separate the engine from the placement, llama3.2:1b and qwen2.5:7b also
ran with both engines pinned to the same card, one of the GTX 1070s. For
Ollama this was a second `ollama serve` on another port with
`CUDA_VISIBLE_DEVICES=<the card's UUID>` and `OLLAMA_VULKAN=0` (2026-12-02);
for vkllm, `--gpu` (2026-12-04, same tool and settings). The build before the
prompt-speed change gave this table's previous vkllm numbers again (1391 and
244 tok/s prompt), so the conditions match:

| one GTX 1070 | Ollama pp | vkllm pp | Ollama tg | vkllm tg |
|---|---|---|---|---|
| llama3.2:1b | **3708** | 2361 | 80.2 | **120** |
| qwen2.5:7b | **562** | 434 | 28.4 | **33.1** |

On one card, vkllm's generation is 15–50% faster. Its prompt processing
runs at 64–77% of llama.cpp's CUDA speed (37–43% before the smaller 8-bit
tile), and short batches are the main gap left.

To run it again (Ollama must be running; models that already have a result
in `--out` are skipped):

```bash
python3 tools/bench_vs_ollama.py --vkllm target/release/vkllm --greedy gemma4:26b,gemma4:31b --out bench-out
python3 tools/bench_vs_ollama.py --vkllm target/release/vkllm --out bench-out --engines vkllm --retry-failed   # after adding a model
python3 tools/bench_vs_ollama.py --table bench-out/results.jsonl   # this table's main columns
```

### Test machine

| part | |
|---|---|
| CPU | AMD Ryzen 7 1700 (8 cores, 16 threads) |
| memory | 32 GB DDR4-2133 |
| GPUs | three GeForce GTX 1070 (8 GB) and one GTX 1660 SUPER (6 GB), 30 GB of VRAM in all, each on a PCIe x1 link; default power limits |
| OS | Windows 10, 64-bit |
| driver | NVIDIA 581.80 (Vulkan 1.3) |

## Memory safety and VRAM

Every Vulkan object is owned by a Rust value whose `Drop` destroys it, and holds
an `Arc` to its device, so nothing outlives its owner. Buffers are sub-allocated
from a few large blocks that free themselves when their last buffer goes away.
Blocks are at most 64 MiB: larger ones crashed NVIDIA cards on Windows when
loading 20 GB models across several GPUs. `VKLLM_BLOCK_MB=<MiB>` sets another
size (see [Allocation blocks](docs/reference.md#allocation-blocks)).
Dropping a `Model` returns all of its VRAM; a test (`unloading_returns_all_vram`)
checks this through `VK_EXT_memory_budget`. Allocations are checked against the
heap budget before they are made, so a model that doesn't fit fails cleanly
instead of exhausting system memory on integrated GPUs. The whole inference
path runs clean under the Khronos validation layer.

## Architecture

```
crates/
  runlog/    the log file of a run: crashes, privacy filter, clean-up
  gguf/      GGUF reader: mmap, metadata, tensor table; CPU dequantization (reference)
  gpu/       Vulkan via ash: instance & device discovery, memory blocks/buffers,
             compute kernels, Recorder (auto barriers, cached descriptor sets,
             timestamps, split submissions)
  engine/    shaders/*.wgsl → SPIR-V (build.rs, one matmul kernel per format)
             arch.rs      hyperparameters from GGUF
             model.rs     loading, layer split across devices, forward pass
             model/stream.rs  experts read from disk: slots in VRAM, cache in
                          system memory
             stream_io.rs the threads that read them
             kernels.rs   pipelines + typed push constants, kernel selection
             devices.rs   --gpu spec parsing
             image/       FLUX.2 [klein], Z-Image: tensor files, Qwen3 text
                          encoder, diffusion ops, VAE decoder, placement, PNG
             repack.rs    GPU weight layouts
             tokenizer.rs BPE / SentencePiece
             sampler.rs   penalties, top-k/p, min-p, typical-p, temperature
             chat.rs      Jinja chat templates (minijinja)
             gotmpl.rs    Go text/template interpreter (Ollama's templates)
             prompt.rs    prompt building: Ollama template > GGUF Jinja > ChatML
             output.rs    <think> / tool-call / gpt-oss harmony / Gemma 4 output parsing
             generate.rs  generation loop, stop strings, prompt-cache reuse
             json.rs      JSON-constrained sampling
             reference.rs CPU forward pass used by tests
  registry/  downloads from Ollama's registry and Hugging Face, and the model store
  server/    HTTP/1.1 server, Ollama /api routes, OpenAI /v1 routes, scheduler
             (which models are loaded, several at once), model manager
  cli/       the `vkllm` binary
  ui/        the `vkllm-ui` desktop window (iced)
docs/
  reference.md       every flag, variable and mechanic
  vkllm-ui.png       the screenshot at the top of this file
tools/
  truncate_gguf.py   cut a registry model down to a few layers for testing
  bench_vs_ollama.py benchmark vkllm against Ollama through the same API requests
  gen_mul_mat_q8.py  generate the 8-bit prompt matmul shaders (mul_mat_q8, mul_mat_id_q8)
release-tools/       dependency license check and the license list for releases (cargo-deny, cargo-about)
THIRD_PARTY_NOTICES.md  credits for code, test data and fonts from other projects
```

A forward pass for `n` tokens on one device: copy the embeddings in, then per
layer: RMS norm → Q/K/V matmuls (+bias) → [q/k norms] → RoPE → [value norm] →
write K/V to the f16 cache (one fused kernel) → attention (flash prefill for
prompts, flash decode for single tokens, else scores → causal softmax →
weighted values) → output matmul accumulated into the residual (Gemma: normed,
then added) → RMS norm → gate/up matmuls → SwiGLU/GELU → down matmul
accumulated into the residual (Gemma: normed, then added, then the layer's
output scale). The last device adds the final norm and the vocabulary
projection for the last token and copies the logits to host memory for sampling.

## Testing

```bash
cargo test --release --workspace            # everything below
VKLLM_TEST_DEVICE=1 cargo test --release -p engine --test kernels   # on another device
```

* `runlog/tests/crashes.rs`: starts programs that panic, access invalid memory,
  overflow their stack and abort, and reads what their logs say; the filter that
  keeps private things out has its tests in `runlog/src/scrub.rs` (no GPU needed);
* `engine/tests/kernels.rs`: every matmul format (both kernels, with bias and
  accumulation), RMS norm, RoPE, SwiGLU and attention (prompt and
  single-token, with windows, sinks and splits) and the 8-bit products,
  dense and per expert (`VKLLM_INT8=1` to run them on GPUs that only emulate
  the dot product), against CPU math, and the KV cache's rounding to the
  nearest f16, bit for bit;
* `engine/tests/image_kernels.rs`: the diffusion kernels (attention with
  causal/padding masks and 128- or 512-wide heads, adaLN, gated residuals,
  table RoPE, SwiGLU, GroupNorm, convolutions with fused upsampling) against
  CPU math;
* `engine/tests/image_model.rs` (with `x/flux2-klein:4b` and/or
  `x/z-image-turbo` downloaded): the tokenizer.json against the GGUF Qwen
  vocabulary, and MLX 4-bit → Q4_1 and 8-bit → Q8_A conversion against MLX's
  own dequantization;
* `engine/tests/model.rs`: GPU logits vs. the CPU reference forward pass for
  each downloaded model, batched vs. token-by-token runs, VRAM release, and
  two models that compute at the same time (each gives what it gives alone);
* `server/src/scheduler/tests.rs`: which models are loaded and unloaded, and
  which requests run when, with pretend models (no GPU needed);
* `engine/tests/tokenizer.rs`: round trips and known token ids, and Gemma 4
  and Gemma 3 against llama.cpp's Gemma 4 test vectors
  (`VKLLM_TEST_GEMMA4=<any gemma4 GGUF>`, `VKLLM_TEST_GEMMA3=<any gemma3 GGUF>`);
* `engine/tests/templates.rs`: renders real Ollama templates
  (`VKLLM_TEMPLATE_DIR=<dir with *.template files>`) and compares Ollama's and
  the GGUF's templates for downloaded models;
* `engine/tests/moe.rs`: GPU vs. CPU reference on GGUFs listed in
  `VKLLM_TEST_MODELS`. Models too big for the test machine can be cut down to a
  couple of layers and a smaller vocabulary straight from the registry, without
  downloading the rest:

  ```bash
  python3 tools/truncate_gguf.py gpt-oss:20b /tmp/tiny-gpt-oss.gguf --layers 2 --vocab 32000
  VKLLM_TEST_MODELS=/tmp/tiny-gpt-oss.gguf cargo test --release -p engine --test moe -- --nocapture
  ```

  `--pick 4,5` keeps chosen layers instead of the first ones (renumbered, with
  per-layer metadata arrays cut to match);
* `engine/tests/gemma4.rs`: GPU vs. CPU reference on a Gemma 4 GGUF in
  `VKLLM_TEST_GEMMA4` (one sliding-window and one global layer are enough),
  batched, token by token and after a rewind, with the real window and with a
  24-position one so the ring cache wraps:

  ```bash
  python3 tools/truncate_gguf.py gemma4:31b /tmp/tiny-gemma4.gguf --pick 4,5 --vocab 32000
  VKLLM_TEST_GEMMA4=/tmp/tiny-gemma4.gguf cargo test --release -p engine --test gemma4 -- --nocapture
  ```

* `engine/tests/gemma3.rs`: the same for Gemma 3 (`VKLLM_TEST_GEMMA3`;
  gemma3:270m's blob runs whole, and also checks that every sixth layer is
  global and that the windowed layers' RoPE is unscaled);
* `engine/tests/mllama.rs`: Llama 3.2 Vision on a GGUF in
  `VKLLM_TEST_MLLAMA`: the image encoder against a CPU re-implementation of
  transformers' (images of 1, 2 and 4 tiles), and the text model with an image
  against the CPU reference, batched, token by token, with more tokens after
  the image, with a second image and with none; with several images (text
  before them, between them and after two in a row, which Meta's vision mask
  decides) batched, token by token, continued from a cached prefix and with
  one image changed; and more images in a row than fit. A cut-down model with one
  self-attention and one cross-attention layer, two local and one global
  encoder layer keeps the whole vocabulary (the image token is its last row):

  ```bash
  python3 tools/truncate_gguf.py llama3.2-vision:11b /tmp/tiny-mllama.gguf --pick 37,38 --vocab 0 --vision 2,1
  VKLLM_TEST_MLLAMA=/tmp/tiny-mllama.gguf cargo test --release -p engine --test mllama -- --nocapture
  ```

* `engine/tests/nemotron_h.rs`: GPU vs. CPU reference for Nemotron-H GGUFs in
  `VKLLM_TEST_NEMOTRON` (a path list), in prompt batches of 16 (so the Mamba2
  state carries over between batches), as one batch and token by token, and
  checks that any rewind clears the cache:

  ```bash
  python3 tools/truncate_gguf.py nemotron-3-nano:4b /tmp/tiny-nemotron.gguf --pick 0,1,2,12 --vocab 32000
  python3 tools/truncate_gguf.py nemotron-cascade-2:30b /tmp/tiny-nemotron-moe.gguf --pick 0,1,2,5 --vocab 32000
  VKLLM_TEST_NEMOTRON=/tmp/tiny-nemotron.gguf:/tmp/tiny-nemotron-moe.gguf cargo test --release -p engine --test nemotron_h -- --nocapture
  ```

* `engine/tests/nemotron_mtp.rs`: Nemotron 3.5's multi-token prediction head
  on GGUFs in `VKLLM_TEST_NEMOTRON_MTP` (a path list): the trunk's logits and
  the head's drafts against the CPU reference (prompts in batches of 16 and
  128), greedy output with and without drafting, and, with drafts taken from
  the plain output with one wrong token at each place, that rejected drafts
  roll the Mamba2 states and the head's cache back (on one device and split
  over two). Keep the prediction block (the last one) when cutting the model
  down:

  ```bash
  python3 tools/truncate_gguf.py nemotron-3.5-lightning /tmp/tiny-lightning.gguf --pick 0,1,2,5,52 --vocab 32000
  VKLLM_TEST_NEMOTRON_MTP=/tmp/tiny-lightning.gguf cargo test --release -p engine --test nemotron_mtp -- --nocapture
  ```

* `engine/tests/qwen4_kernels.rs`: Qwen 4's own kernels (hyper-connection
  mixing, the Gated DeltaNet preparation, recurrence and gated norm with
  either gate, the Engram gate and convolution, QSA's key pooling, scores,
  block selection and mask) and Qwen 3.5's gated shared expert
  (`shexp_add`) against CPU math on random data, including state carried
  over from one call to the next (`VKLLM_TEST_DEVICE=<index>` picks the
  GPU);
* `engine/tests/qwen4.rs`: Qwen 4 on the real GGUF in `VKLLM_TEST_QWEN4`
  (the CPU reference doesn't cover it), once with the 8-bit prompt matmuls
  and once with the float ones. With the float ones, the same tokens in
  one batch, in batches of 16 and with the last 8 one at a time must give
  the same logits (the recurrent states and the Engram history carry
  across batches) and a rewind must clear the cache. With
  `VKLLM_TEST_QWEN4_REF`, both runs must match llama.cpp's logits for the
  same token ids and its greedy continuation, also for a prompt past 2048
  tokens where QSA keeps only each query's 512 best blocks. The logit
  tolerance is loose (a fifth of the range, a twenty-fifth on average):
  this model amplifies rounding, and vkllm's 8-bit and float runs differ
  from each other about as much as from llama.cpp, while all pick the same
  tokens. The reference folder comes from a llama.cpp build that knows
  `qwen4exp` (any small program that evaluates `ids.txt`, writes the last
  row of `llama_get_logits` as f32 to `logits.bin` and greedy-decodes a
  few tokens into `greedy.txt`):

  ```bash
  VKLLM_TEST_QWEN4=/path/to/qwen4.gguf VKLLM_TEST_QWEN4_REF=/path/to/ref VKLLM_TEST_DEVICES=1,2 \
      cargo test --release -p engine --test qwen4 -- --nocapture
  ```

* `engine/tests/qwen35.rs`: Qwen 3.5 and 3.6 (`qwen35`, `qwen35moe`) on the
  real GGUF in `VKLLM_TEST_QWEN35`, the same way: one batch, batches of 16
  and single tokens must agree on the float path, and with
  `VKLLM_TEST_QWEN35_REF` (a folder laid out like Qwen 4's) both runs must
  match llama.cpp's logits (within a tenth of the range, a fiftieth on
  average) and its greedy continuation, for a second, longer prompt too
  (`ids_long.txt`). `VKLLM_TEST_GREEDY_MIN=<n>` lets the continuation part
  from llama.cpp's after n tokens, for prompts where two tokens nearly tie:

  ```bash
  VKLLM_TEST_QWEN35=/path/to/qwen35.gguf VKLLM_TEST_QWEN35_REF=/path/to/ref VKLLM_TEST_DEVICES=1,2 \
      cargo test --release -p engine --test qwen35 -- --nocapture
  ```

* `engine/tests/minicpm5.rs`: MiniCPM5 on the real GGUF in
  `VKLLM_TEST_MINICPM5` against the llama.cpp reference folder in
  `VKLLM_TEST_MINICPM5_REF` (laid out like Qwen 3.5's, with both prompts,
  their ids, logits and greedy continuations): the tokenizer must give
  llama.cpp's ids for both prompts (no GPU needed), and with the 8-bit and
  the float prompt matmuls the logits (within a tenth of the range, a
  fiftieth on average) and greedy continuations must match llama.cpp's,
  and one batch, batches of 16 and single tokens must agree:

  ```bash
  VKLLM_TEST_MINICPM5=/path/to/minicpm5.gguf VKLLM_TEST_MINICPM5_REF=/path/to/ref VKLLM_TEST_DEVICES=1,2 \
      cargo test --release -p engine --test minicpm5 -- --nocapture
  ```

* `engine/tests/inkling_kernels.rs`: Inkling 2's own kernels (depth
  mixing, the loop controller, short convolutions with their history ring,
  the query/key caps and cache stores, the softmax with relative-position
  bias and sinks, SITU and the output gate) and its draft model's (the
  feature mix, the BF16 row gather and the Markov head's step) against CPU
  math on random data (`VKLLM_TEST_DEVICE=<index>` picks the GPU);
* `engine/tests/inkling.rs`: Inkling 2 Mini on the real GGUF in
  `VKLLM_TEST_INKLING` against the llama.cpp reference folder in
  `VKLLM_TEST_INKLING_REF` (two prompts, the long one past the sliding
  window, with their ids, logits and greedy continuations): the tokenizer
  must give llama.cpp's ids (no GPU needed); with the 8-bit and the float
  prompt matmuls the logits (within a tenth of the range, the long prompt a
  fifth) and greedy continuations must match llama.cpp's, and one batch,
  batches of 16, single tokens and a rewind must agree. With
  `VKLLM_TEST_INKLING_DRAFT` (the tag's draft model), greedy output with 1,
  4 and 7 drafts, and with up to 7 as the draft-length tuner picks them,
  must equal plain greedy output, and with
  `VKLLM_TEST_INKLING_DRAFT_REF` (a run of llama.cpp's DSpark driver) the
  drafted blocks must match llama.cpp's:

  ```bash
  VKLLM_TEST_INKLING=/path/to/model.gguf VKLLM_TEST_INKLING_REF=/path/to/ref \
      VKLLM_TEST_INKLING_DRAFT=/path/to/draft.gguf VKLLM_TEST_INKLING_DRAFT_REF=/path/to/draft-ref \
      VKLLM_TEST_DEVICES=1,2 cargo test --release -p engine --test inkling -- --nocapture --test-threads 1
  ```

* `engine/tests/vision.rs`: the image encoder of a vision projector (Qwen
  3.5, 3.6 and 4, Gemma 3 and 4, LLaVA, Inkling 2) in `VKLLM_TEST_VISION_PROJECTOR`: its
  embeddings of the reference folder's `image.png` must match llama.cpp's
  `mtmd` (within 5% per row, 1% on average). With `VKLLM_TEST_VISION`, the
  text model's logits after a prompt holding the image (as one batch, in
  small batches and token by token) and its greedy continuation must match
  llama.cpp's, also while drafting with the model's multi-token prediction
  head. Convert the projector to F32 for the reference: with BF16 weights
  llama.cpp's CPU backend rounds the activations to BF16, which alone moves
  its embeddings by about 1%:

  ```bash
  VKLLM_TEST_VISION_PROJECTOR=/path/to/projector.gguf VKLLM_TEST_VISION_REF=/path/to/ref \
      VKLLM_TEST_VISION=/path/to/model.gguf VKLLM_TEST_DEVICES=1,2 VKLLM_TEST_DEVICE=1 \
      cargo test --release -p engine --test vision -- --nocapture --test-threads 1
  ```

* `engine/tests/qwen35_mtp.rs`: Qwen 3.6's multi-token prediction head on
  the real GGUF in `VKLLM_TEST_QWEN35_MTP` (qwen3.6:27b or 35b): with
  `VKLLM_TEST_QWEN35_MTP_REF`, the head's three greedy drafts and their
  logits must match llama.cpp's head (from a small program on its public
  API that runs the head as its `draft-mtp` driver does); greedy output
  must be the same with 1, 2 and 4 drafts as without (the plain run takes
  the prompt's last token alone, as drafting does, so both round alike);
  and after drafts
  with a wrong token at every place, the Gated DeltaNet states and the
  head's cache must be back where a fresh run's are:

  ```bash
  VKLLM_TEST_QWEN35_MTP=/path/to/qwen36.gguf VKLLM_TEST_QWEN35_MTP_REF=/path/to/ref VKLLM_TEST_DEVICES=1,2 \
      cargo test --release -p engine --test qwen35_mtp -- --nocapture --test-threads 1
  ```

* `engine/src/placement/tests.rs` (no GPU): the automatic placement
  planner on made-up devices and models: the fastest set wins and fewer
  devices only within 3% of it, draft models kept with the layers they read, a
  loop core and its draft on one device, models too big for one device or
  for all, the automatic context per set of devices, measured layer times,
  and 300 random devices and models whose plans must keep every rule;
* `engine/tests/placement.rs`: automatic placement of the downloaded models
  in `VKLLM_TEST_PLACEMENT` (names in the model store, with their draft
  models and projectors, or GGUF paths): a load with nothing allowed in
  system memory must use what `Model::place` planned (devices, order and
  layers, the draft where the plan kept room for it), `fewest` must use the
  fewest devices, and a short prompt must give the same best token and
  logits (within 2% of their range) with `auto` as with `fewest`:

  ```bash
  VKLLM_TEST_PLACEMENT=qwen2.5:7b,gemma4:26b,inkling-2-mini VKLLM_TEST_DEVICES=0,1,2 \
      cargo test --release -p engine --test placement -- --nocapture --test-threads 1
  ```

* `engine/tests/stream.rs`: experts read from disk. Each mixture-of-experts
  model in `VKLLM_STREAM_MODELS` (names in the model store, or GGUF paths; it
  must fit in VRAM) is loaded whole and with its experts streamed through
  small caches, and must give the same logits for a short prompt, a long one
  and single tokens:

  ```bash
  VKLLM_STREAM_MODELS=gpt-oss:20b,qwen3-coder:30b VKLLM_STREAM_DEVICES=1,2 \
      cargo test --release -p engine --test stream -- --nocapture
  ```

* `engine/tests/ergo.rs`: Amazon Ergo on a tiny random model it writes itself,
  in both conversions in use, against a CPU reference: experts in VRAM and
  streamed, the core as it is and as 8-bit, and its draft model.

## Next steps

* Run and tune on discrete AMD, NVIDIA and Intel GPUs, and on Windows (rows
  per subgroup in the matrix-vector kernel, tile sizes, subgroup size control).
* Faster prompt processing on one GPU: on a GTX 1070, vkllm's prompts run at
  64–77% of llama.cpp's CUDA speed ([vkllm vs Ollama](#vkllm-vs-ollama)), and
  batches of under 128 tokens (a short chat turn, or the last few tokens of a
  prompt just over 512) cost nearly as much as 128: a narrower 8-bit tile for
  them.
* Cooperative-matrix (tensor core) matmul where `VK_KHR_cooperative_matrix` exists.
* Overlap devices during prompt processing (pipeline the batch across GPUs) and
  zero-copy hand-off via `VK_EXT_external_memory_host`.
* Ring KV caches for gpt-oss's sliding-window layers too (only 128 positions
  needed; Gemma 3 and 4 have them), with snapshots that can hold them.
* Gemma 4: flash prefill for 512-wide heads, vision, E2B/E4B, and cheaper
  verify batches for speculative decoding (on Tesla P40s, with the
  [draft length](docs/reference.md#draft-length) tuner, it speeds up greedy
  text by 8% on e4b, 20% on 26b and 31% on 31b, but doesn't pay off at
  temperature 1 yet). Also find
  why gemma4:31b's temperature-0 generation slowed from 7.4 to 5.7 tok/s on
  the four-GPU test machine between the 2026-12-02 and 2026-12-03 builds
  (same text; not bisected yet).
* Cheaper verify batches for every kind of drafting: on a Tesla P40 the
  few-token matrix kernel (`mul_mat_vec_mt`) takes 1.6× a single token's
  time for 2 tokens of Q4_K weights, which is most of what qwen3.6:27b's
  drafting costs (its sampled prose gains almost nothing). The inputs, not
  the weights, seem to be the bottleneck: ideas are staging them in
  workgroup memory, or reading them as 8-bit values with the int8 dot
  product.
* Qwen 4's multi-token prediction block (left on disk).
* Inkling 2: its draft model when the model is split over devices (it reads
  hidden states from layers in the loop core and the last layer, so now
  everything must sit on one device), and cheaper verify batches for
  mixtures of experts (each token of a batch reads its own 8 experts, so
  verifying 4 drafts costs 2.6× a single token on a P40, and the draft
  gains at most 3% there).
* More architectures (Gemma 2, Phi-3, Granite, Mistral Nemo, DeepSeek V2/V3,
  MiniCPM5's 15B-A2.5B mixture of experts with its DSpark draft model),
  the other IQ* formats, KV-cache quantization.
* Ollama's preference for the GGUF's template also for the other models
  it applies to (deepseek-r1:14b and 32b, llama3.2-vision:11b), with
  their output parsers; and Ollama's default of thinking on for every
  thinking model that has no `think` in the request.
* Nemotron-H: faster Q5_0 matrix-vector products (most of nemotron-3-nano's
  weights), a chunked (SSD) scan for long prompts, and state checkpoints so a
  chat turn needn't re-read the whole conversation.
* JSON-schema-constrained output, parallel requests.
* Vision: a faster Llama 3.2 Vision encoder (about 10 s per image on a GTX
  1660 SUPER), and more vision models (Gemma 4's E2B and E4B, MiniCPM-V,
  Qwen3-VL, LLaVA 1.6's tiled images).
* `vkllm run` talking to a running server instead of loading its own copy.

## License

Copyright (C) 2026 Pasquale Nicola Popolizio.

vkllm is licensed under the [GNU Affero General Public License v3.0 or
later](LICENSE) (`AGPL-3.0-or-later`). You may use, change and share it, also
commercially. If you distribute a modified version, or let people use one over
a network (for example as an API server), you must offer them its source code
under the same license.

Parts of vkllm come from or follow other projects (llama.cpp, Ollama, Hugging
Face Transformers and Diffusers, Google's Gemma 4 chat template in the test
data), and the desktop UI has two fonts built in.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) credits them, with their
licenses. Every Rust crate vkllm depends on is under an AGPL-compatible
license: `cargo deny --config release-tools/deny.toml check licenses` checks
it, and binary releases carry the crates' license texts in
`THIRD-PARTY-LICENSES.md`, generated by cargo-about
([release-tools/README.md](release-tools/README.md) has both commands).

Users of a server can find its source: `GET /api/version` returns the license
and the source URL (`source`), and the desktop UI's **Source code** button
opens it. Both come from `repository` in the workspace `Cargo.toml`; if you
run a modified vkllm for other people, point it at your modified source.

Models are not part of vkllm: each model you pull keeps its own license, which
`/api/show` returns.
