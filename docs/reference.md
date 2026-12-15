# vkllm reference

Everything the `vkllm` binary, the server and the engine can be told, and
how the mechanics behind the options work. The [README](../README.md) is the
overview; this page is the complete list. Facts here are taken from the source
(the file is named where it helps).

* [Commands and flags](#commands-and-flags)
* [Environment variables](#environment-variables)
* [Config file](#config-file)
* [Where settings come from](#where-settings-come-from)
* [Read-only model folders](#read-only-model-folders)
* [GPU selection (`--gpu` / `-g`)](#gpu-selection---gpu---g)
* [Layer splitting across GPUs](#layer-splitting-across-gpus)
* [Memory: weights, KV cache and scratch buffers](#memory-weights-kv-cache-and-scratch-buffers)
  * [Allocation blocks](#allocation-blocks)
    * [Finding a load crash](#finding-a-load-crash)
* [Context length, truncation and context shift](#context-length-truncation-and-context-shift)
* [Ring KV caches (Gemma 3 and 4)](#ring-kv-caches-gemma-3-and-4)
* [Recurrent state (Nemotron-H, Qwen 4)](#recurrent-state-nemotron-h-qwen-4)
* [KV-cache prefix reuse and snapshots](#kv-cache-prefix-reuse-and-snapshots)
* [Kernel selection](#kernel-selection)
  * [Matrix-vector kernels and rows per subgroup](#matrix-vector-kernels-and-rows-per-subgroup)
  * [Prompt matmuls: large, small and 8-bit](#prompt-matmuls-large-small-and-8-bit)
  * [Attention: flash prefill and flash decode](#attention-flash-prefill-and-flash-decode)
  * [Gemma 3](#gemma-3)
  * [Nemotron-H (Mamba2 hybrid)](#nemotron-h-mamba2-hybrid)
  * [Qwen 4 (hyper-connections, Gated DeltaNet, QSA, Engram)](#qwen-4-hyper-connections-gated-deltanet-qsa-engram)
  * [Llama 3.2 Vision](#llama-32-vision)
  * [Q4_K and Q6_K layouts](#q4_k-and-q6_k-layouts)
  * [Gemma 4 mixture of experts (26B-A4B)](#gemma-4-mixture-of-experts-26b-a4b)
  * [Speculative decoding with Gemma 4's draft model](#speculative-decoding-with-gemma-4s-draft-model)
  * [Multi-token prediction (Nemotron 3.5)](#multi-token-prediction-nemotron-35)
  * [Sampling on the GPU](#sampling-on-the-gpu)
  * [Split submissions](#split-submissions)
* [Image generation](#image-generation)
  * [Q8_A weights](#q8_a-weights)
  * [Z-Image](#z-image)
* [Benchmarking and profiling](#benchmarking-and-profiling)
* [Tests](#tests)
* [Licensing and release notices](#licensing-and-release-notices)

## Commands and flags

Global flags, accepted before or after any subcommand:

| flag | meaning |
|---|---|
| `--models <DIR>` | Model directory for this run. Repeatable; the first receives downloads, the rest are read-only. Overrides `$VKLLM_MODELS` and `vkllm config models`. |
| `--help`, `-h` / `--version`, `-V` | Help / version (clap). |

### `vkllm devices [-v]`

Lists every Vulkan device: index, name, type, vendor, free / total VRAM,
driver, and `[unusable: why]` for devices that can't run vkllm (needs Vulkan
1.1, a compute queue, subgroup arithmetic in compute shaders and large enough
compute limits).

| flag | meaning |
|---|---|
| `-v`, `--verbose` | Also the UUID, Vulkan version, subgroup size, max workgroup size, shared memory, max storage-buffer range, max allocation, int8 dot product support (`accelerated`, `supported, not accelerated` or `not supported`), every memory heap (size, budget, used, device-local) and every memory type. |

### `vkllm run <MODEL> [PROMPT]`

Chats with a model (no prompt: interactive) or completes one prompt. `MODEL`
is a model name (`qwen2.5:0.5b`, `user/model:tag`, `hf.co/org/repo:Q4_K_M`)
or a path to a `.gguf` file. A name that isn't downloaded yet is pulled first.

| flag | default | meaning |
|---|---|---|
| `-g`, `--gpu <SPEC>` | `auto` | Devices to use, see [GPU selection](#gpu-selection---gpu---g). `auto` uses the devices (and split) saved in the config file, if any, else every usable GPU. |
| `--split <A,B,…>` | speed-aware | Relative share of layers per device, in `--gpu` order. See [Layer splitting](#layer-splitting-across-gpus). |
| `--ctx <N>` | `0` | Context length in tokens. `0` picks one from total VRAM, see [Context length](#context-length-truncation-and-context-shift). |
| `--batch <N>` | `512` | Most prompt tokens per forward pass (clamped to 1..4096). Larger batches use more scratch memory. |
| `--temperature <T>` | model / 0.8 | Sampling temperature; 0 is greedy. |
| `--seed <N>` | random | Sampling seed (image models: noise seed). |
| `-n`, `--num-predict <N>` | unlimited | Most tokens to generate. |
| `--system <TEXT>` | model's | System prompt (default: the model's Ollama `system` layer). |
| `--raw` | off | Send the prompt as raw text, no chat template, no history. |
| `--think <V>` | model's | Thinking models: `true`, `false`, or `low` / `medium` / `high` (gpt-oss reasoning effort). |
| `-v`, `--verbose` | off | After each reply: prompt tokens (cached), prompt and generation speed, end reason (`stop`, `length`, `cancel`); also the prompt template in use. Image models: encode / denoise / decode times. |
| `--profile` | off | After each reply: GPU time per generated token per kernel, per device with several GPUs, and host time per token. See [Profiling](#benchmarking-and-profiling). |
| `--validate` | off | Run under the Khronos validation layer (`VK_LAYER_KHRONOS_validation`, warns if not installed). |
| `--width <PX>` | `1024` | Image models: width (64..2048, rounded to a multiple of 16). |
| `--height <PX>` | `1024` | Image models: height (same rules). |
| `--steps <N>` | model's | Image models: denoising steps (clamped to 1..100). Default: 4 for FLUX.2 [klein], 9 for Z-Image-Turbo. |
| `-o`, `--output <FILE>` | from prompt | Image models: PNG to write. Default: the first 40 characters of the prompt, lower-cased, non-alphanumerics as `-`, plus `.png`. |
| `-i`, `--image <FILE>` | none | [Llama 3.2 Vision](#llama-32-vision): a PNG, JPEG or WebP to ask about. It goes with the first message, and again with the first after `/clear`. Other models refuse it. |

Other sampling options (top-k, top-p, penalties, stop strings, …) come from
the model's Ollama `params` layer; `run` has no flags for them (the server
takes them as `options`).

Interactive commands: `/bye`, `/exit` or `/quit` ends the chat, `/clear`
forgets the history (keeping the system prompt), and a line starting with
`"""` begins a multi-line message that ends at a line ending in `"""`.
Reasoning is printed dimmed on a terminal, under `Thinking...`; tool calls
are printed as `[tool call] name(arguments)`.

The load line shows, per device: its index and name, its layer range
(`+ output` on the device with the output matrix), weight, KV-cache and scratch
bytes, `(weights, kv, scratch in system memory)` naming whichever of them
didn't fit in VRAM (each also prints a warning), and
`gemv TYPE=N` for weight formats whose matrix-vector kernel was tuned to N > 1
rows per subgroup.

### `vkllm bench <MODEL>`

Measures prompt processing and generation speed. Runs one warm-up pass, then
`-r` measured passes, and prints the best and the median of each.

| flag | default | meaning |
|---|---|---|
| `-g`, `--gpu <SPEC>` | `auto` | As for `run` (including the saved config). |
| `--split <A,B,…>` | speed-aware | As for `run`. |
| `-p`, `--prompt <N>` | `512` | Prompt tokens per pass (must be at least 1). |
| `-n`, `--gen <N>` | `128` | Generated tokens per pass. |
| `-r`, `--reps <N>` | `5` | Measured passes (must be at least 1). |
| `--batch <N>` | `512` | Prompt batch size, as for `run`. |

How it measures: the prompt is pseudo-random (xorshift, fixed seed) non-control
tokens from the first 32,000 ids, so runs are repeatable. Each pass clears the
cache, processes the prompt, then generates greedily with the argmax taken on
the GPU (as in normal generation, no penalties). Generation therefore runs at a
context of `-p` tokens: `-p 6000` measures long-context decoding too. The
context is `p + n + 16` tokens (at least 256). There is no `--validate` or
`--profile` here; use `run -v --profile` for a breakdown.

Single runs vary a lot on laptops and shared machines (clock scaling, other
work on the memory bus); compare best or median of several reps.

### `vkllm serve`

Serves the Ollama API and the OpenAI-compatible `/v1` routes (see the README
for the endpoint list). One request runs at a time; others queue.

| flag | default | meaning |
|---|---|---|
| `--host <ADDR>` | `$OLLAMA_HOST`, config, `127.0.0.1:11434` | Address: `host`, `host:port`, `:port`, `[v6]:port`, optional `http://`/`https://` prefix. A host without a port gets 11434; `:port` binds 127.0.0.1. |
| `-g`, `--gpu <SPEC>` | `$VKLLM_DEVICES`, config, every GPU | Devices, see [GPU selection](#gpu-selection---gpu---g). |
| `--split <A,B,…>` | `$VKLLM_SPLIT`, config, speed-aware | Layer shares. |
| `--ctx <N>` | `$OLLAMA_CONTEXT_LENGTH`, config, `0` | Default context length; `0` = by VRAM. A request's `options.num_ctx` overrides it for that load. |
| `--batch <N>` | `512` | Default prompt batch; `options.num_batch` overrides it. |
| `--keep-alive <DUR>` | `$OLLAMA_KEEP_ALIVE`, config, `5m` | How long an idle model stays loaded. Seconds (`300`), or units `h`, `m`, `s`, `ms` combined (`1h30m`, `2.5s`); `0` unloads right after each request; any negative value keeps it forever. A request's `keep_alive` overrides it. |
| `--no-host-memory` | off | Fail a load instead of putting weights, KV cache or scratch buffers in system memory when VRAM is full. |
| `--validate` | off | Khronos validation layer. |

`GET /api/version` answers with Ollama's `version` (`0.12.6`, the Ollama API
level vkllm matches; Ollama clients read only this), `vkllm` (vkllm's own
version), `license` (`AGPL-3.0-or-later`) and `source` (the source code URL,
the workspace `repository` in `Cargo.toml`; see [Licensing and release
notices](#licensing-and-release-notices)).

A request whose `num_ctx` differs from the loaded copy's reloads the model
(`num_ctx` 0 matches whatever the loaded model got); `num_batch` only applies
when a load happens anyway. A model created from another one with the same
weights (`/api/create`) reuses the loaded GPU copy and KV cache. Loading
another model, or an image model, unloads the current one first. A request
that panics unloads the model so the next one starts clean.

### `vkllm pull <MODEL>`

Downloads from `registry.ollama.ai` (or `hf.co/...`) into the first model
directory. Resumes partial downloads and verifies every blob's sha256. Blobs
already in any model directory (including read-only ones) are not downloaded
again. If the first directory is [read-only](#read-only-model-folders), it
fails at once with a message saying how to add a writable one.

### `vkllm list` (alias `ls`)

Name, architecture (or image pipeline), short digest, size and age of every
model in all model directories. `*` marks architectures vkllm can't run yet.
Loose `.gguf` files outside Ollama's layout are not listed; run them by path.

### `vkllm inspect <MODEL|FILE.gguf> [--tensors]`

GGUF version, every metadata key (long strings and arrays abbreviated) and
tensor count and bytes per weight type. `--tensors` also lists every tensor
with its type and dimensions.

### `vkllm rm <MODEL>...`, `vkllm cp <SOURCE> <DESTINATION>`

Delete models (only from the first model directory) / copy a model under a
new name (the blobs are shared). Both fail with an explanation when the first
directory is [read-only](#read-only-model-folders).

### `vkllm config`

| form | meaning |
|---|---|
| `vkllm config` | Show the config file path, the model directories in effect and where they came from. Each line has the model count and a role: `downloads go here`; `first, but read-only here: pull, cp and rm fail; models still run` (see [Read-only model folders](#read-only-model-folders)); `read-only` (only read); or `Ollama's, read-only` for Ollama's own stores, which are always searched. |
| `vkllm config models <DIR>...` | Save model directories. The first is created if missing and receives downloads; others must exist. A path to `.ollama` or to a `blobs`/`manifests` folder is normalized to the store. Warns about loose `.gguf` files that won't be listed. |
| `vkllm config models --reset` | Forget the saved directories (back to the default). |

### `vkllm-ui`

The desktop window (see README). It saves `devices`, `split`, `host`,
`num_ctx` and `keep_alive` into the config file, and runs `vkllm serve` (the
binary next to it) as a child process.

The **Model folders** section at the top of the Models tab shows and edits the
config file's `models` list, the same setting as `vkllm config models`:

* Each folder in effect is listed with its model count and role: `downloads
  go here` (the first), `read-only here: no downloads` (a first folder vkllm
  can't write, see [Read-only model folders](#read-only-model-folders)), `read
  from`, `read from (read-only drive)`, `Ollama's store, always read`, or `not
  found`.
* **Add** (or Enter) adds the typed folder; **Browse…** opens the system
  folder picker (the xdg-desktop-portal file chooser on Linux, the standard
  dialog on Windows) and adds the folder picked; where no picker is available
  nothing happens, and the path can be typed instead. Paths are normalized like
  `vkllm config models` (`~` expanded, `.ollama` and `blobs`/`manifests`
  folders mapped to the store, surrounding quotes dropped) and must be
  existing folders. A new folder goes last, so downloads keep going where they
  went: with nothing saved yet, adding a folder saves the default folder
  first and the new one after it.
* **Use for downloads** moves a folder to the front. **Remove** takes it off
  the list (nothing on disk is deleted); removing the last one, or **Use
  default**, clears the setting.
* Every change is saved at once and the store is reopened, so the model list
  and Pull use the new folders. A server started from the window keeps the
  folders it started with; the section then offers **Restart server**.
* While `$VKLLM_MODELS` is set it decides the folders (for the window and the
  server it starts), so the list is shown but can't be edited.
* Models outside the first folder, or in a read-only first folder, show
  `read-only` instead of a Delete button.

**Source code (AGPL-3.0)**, at the right end of the status bar, opens the
source code URL (the workspace `repository`) in the default browser
(`xdg-open` on Linux, `explorer` on Windows, `open` on macOS) and shows the
license and URL in the status bar; if no browser can be started, the status
bar shows the URL to copy.

## Environment variables

User-facing:

| variable | read by | values | effect |
|---|---|---|---|
| `VKLLM_MODELS` | all commands, UI | path list (`;` on Windows, `:` elsewhere) | Model directories, as `--models`. Wins over the saved list, which `vkllm-ui` then shows but can't edit. |
| `VKLLM_CONFIG` | all commands, UI | file path | Config file location. |
| `VKLLM_CACHE` | all GPU work | directory | Pipeline cache directory (default `$XDG_CACHE_HOME/vkllm`, `~/.cache/vkllm`, `%LOCALAPPDATA%\vkllm\cache`). |
| `VKLLM_BLOCK_MB` | all GPU work | MiB, positive integer | Largest memory block buffers are packed into (default 64, never above the device's `maxMemoryAllocationSize`); `1024` restores the old size. Any other value fails every allocation with an error naming the variable. See [Allocation blocks](#allocation-blocks). |
| `VKLLM_DEVICES` | `serve` | device spec | Default `--gpu`. |
| `VKLLM_SPLIT` | `serve` | `3,1` | Default `--split`; an unparsable value is an error. |
| `OLLAMA_HOST` | `serve` | address | Default `--host`. |
| `OLLAMA_CONTEXT_LENGTH` | `serve` | integer | Default `--ctx` (ignored if not a number). |
| `OLLAMA_KEEP_ALIVE` | `serve` | duration | Default `--keep-alive`. |
| `OLLAMA_ORIGINS` | `serve` | comma list | Extra allowed CORS origins; `*` allows all, a trailing `*` is a prefix match. Localhost, `127.0.0.1`, `0.0.0.0`, `[::1]` and `app://`, `file://`, `tauri://`, `vscode-webview://`, `vscode-file://` origins are always allowed; a request carrying any other `Origin` header gets 403. |
| `OLLAMA_MODELS` | all commands | directory | An Ollama store searched read-only (as are `~/.ollama/models` and `/usr/share/ollama/.ollama/models`). |

Performance switches (read when a model loads; they apply per device):

| variable | values | effect |
|---|---|---|
| `VKLLM_INT8` | `0`, `1`, unset | 8-bit prompt matmuls. Unset: on where the int8 dot product is accelerated and, when the device has GPU timestamps, a load-time timing finds it faster than the float path (see [Prompt matmuls](#prompt-matmuls-large-small-and-8-bit)). `0`: off. `1`: on wherever the dot product is supported, even emulated (much slower; submissions are also cut 8× smaller to stay under driver timeouts). |
| `VKLLM_INT8_IMAGES` | `1`, else off | Image models' text encoder and transformer use the 8-bit matmuls too. Only exactly `1` turns it on, and only where `VKLLM_INT8` leaves the 8-bit path on, so emulated devices also need `VKLLM_INT8=1`; `VKLLM_INT8=0` wins. See [Image generation](#image-generation). |
| `VKLLM_FLASH_ATTN` | `0` | Turn off flash prefill (prompt attention from the cache); use scores → softmax → values kernels. |
| `VKLLM_FLASH_DECODE` | `0` | Turn off flash decode (single-token attention in one pass); use the three-kernel path. |
| `VKLLM_GEMV_ROWS` | `1`, `2`, `4` | Fix the matrix-vector rows per subgroup for every format (skips tuning). Any other value fails the load. |
| `VKLLM_SMALL_MATMUL` | integer | Largest batch that uses the 32-token-tile matmul (default 32; `0` turns it off). Also the cut-off below which the 8-bit path is not used. |
| `VKLLM_PIPELINE_CHUNK` | integer | Micro-batch size for [pipelined prompts](#pipelined-prompts-across-devices) on 2+ devices (default 128, or 256 for mixture-of-experts models; capped at `--batch`; `0` turns pipelining off). Read once per process. |
| `VKLLM_DRAFT` | integer | [Speculative decoding](#speculative-decoding-with-gemma-4s-draft-model) with Gemma 4's draft model or Nemotron 3.5's [multi-token prediction head](#multi-token-prediction-nemotron-35): tokens drafted per round (at most 8 with a draft model, 4 with the head). Wins over the request's `draft_num_predict` option. Unset and without the option: 3 at temperature ≤ 0.5, off above. `0` doesn't load the draft model. The prediction head is only loaded when this is 1 or more. |

Diagnostics:

| variable | effect |
|---|---|
| `VKLLM_DEBUG_PROMPT` | `run`: print every rendered prompt. |
| `VKLLM_LOG_REQUESTS` | `serve`: print each request's method, path and first 4,000 characters of its body. |
| `VKLLM_CPU_SAMPLING` | Any value but `0`: read back every logit and sample on the CPU (normally only the top-k candidates cross to the host). |
| `VKLLM_PROFILE_SHAPES` | With `--profile`: name matrix products by `m×k×n` as well as kernel. |
| `VKLLM_DRAFT_TIMING` | `run` and `serve` with a draft model or prediction head: print the time spent drafting and verifying. |
| `VKLLM_PROFILE_PROMPT` | With `--profile`: also count prompt batches, which `--profile` otherwise skips. The "per generated token" averages then cover every batch (plain path only, not pipelined prompts). |
| `VKLLM_IMAGE_SYNC` | Image models: wait for each piece of GPU work, print per-stage submissions, total and slowest time, and name the stage that fails. Slower. |
| `VKLLM_VERBOSE` | Print total load time (LLM and image models); for Z-Image also the placement and each device's weights in VRAM and host memory. |
| `VKLLM_LOAD_TRACE=<file>` | LLM loading: append each allocation, tensor upload and copy to `<file>`, flushed to disk line by line so the last step before a system crash survives. Slower loads. See [Finding a load crash](#finding-a-load-crash). |

Build, UI and tests:

| variable | effect |
|---|---|
| `VKLLM_DUMP_WGSL` | Build time: also write each preprocessed shader as `.wgsl` next to its `.spv` in Cargo's `OUT_DIR`. |
| `VKLLM_UI_SCREENSHOTS=<dir>` | `vkllm-ui` screenshot mode: visit every tab, save screenshots to `<dir>`, exit. |
| `VKLLM_UI_START` | In screenshot mode: start the server on the Server tab and wait for it. |
| `VKLLM_UI_PROMPT`, `VKLLM_UI_MODEL` | In screenshot mode: send this prompt (to this model) on the Chat tab and wait for the reply. |
| `VKLLM_TEST_DEVICE=<index>` | Kernel, image-kernel, Qwen 4 kernel (`qwen4_kernels`) and bandwidth tests: run on this device. |
| `VKLLM_VALIDATION` | Kernel tests: enable the validation layer. |
| `VKLLM_Q8_SHAPE=ty,m,k,n` | `matmul_q8_formats` test: one shape only (e.g. `q4_k,2048,1024,64`). |
| `VKLLM_TEST_MODELS=a.gguf,b.gguf` | `moe` test: GGUFs to check against the CPU reference. |
| `VKLLM_TEST_TOKENS=<n>` | `moe`, `gemma4`, `gemma3` and `nemotron_h` tests: prompt length (default 150, 120, 120 and 100). |
| `VKLLM_TEST_GEMMA4=<file.gguf>` | `gemma4` and `tokenizer` tests: a (truncated) Gemma 4 GGUF to check against the CPU reference and llama.cpp's tokenizer vectors. |
| `VKLLM_TEST_GEMMA3=<file.gguf>` | `gemma3` and `tokenizer` tests: a (truncated) Gemma 3 GGUF (gemma3:270m's blob works whole) to check against the CPU reference, and its vocabulary against llama.cpp's Gemma 4 tokenizer vectors. |
| `VKLLM_TEST_MLLAMA=<file.gguf>` | `mllama` test: a (cut-down) Llama 3.2 Vision GGUF whose image encoder and text model (with an image) are checked against the CPU reference. |
| `VKLLM_TEST_NEMOTRON=a.gguf:b.gguf` | `nemotron_h` test: (truncated) Nemotron-H GGUFs, a path list, to check against the CPU reference. |
| `VKLLM_TEST_NEMOTRON_MTP=a.gguf:b.gguf` | `nemotron_mtp` test: (truncated) Nemotron-H GGUFs with a multi-token prediction block (nemotron-3.5-lightning), a path list: the head's drafts against the CPU reference, and speculative against plain greedy output, also after rejected drafts and split over two devices. |
| `VKLLM_TEST_QWEN4=<file.gguf>` | `qwen4` test: a Qwen 4 (`qwen4exp`) GGUF, whole (the test runs the real model), loaded twice: with the 8-bit prompt matmuls and with the float ones (the test sets `VKLLM_INT8` itself). With the float ones one batch, batches of 16 and single tokens must agree; with `VKLLM_TEST_QWEN4_REF` both must match llama.cpp. |
| `VKLLM_TEST_QWEN4_REF=<dir>` | `qwen4` test: a folder with `ids.txt` (comma-separated token ids) and `logits.bin` (llama.cpp's f32 logits after them), optionally `ids_long.txt` / `logits_long.bin` for a prompt past 2048 tokens (QSA's block selection), `prompt.txt` / `prompt_long.txt`, the text behind the ids, to check the tokenizer too, and `greedy.txt` / `greedy_long.txt`, llama.cpp's greedy continuation (comma-separated ids), which vkllm's must equal. Logits must have the same best token, every one within a fifth of the logit range and the mean difference within a twenty-fifth: this model amplifies rounding, and vkllm's own 8-bit and float runs differ by about as much. |
| `VKLLM_TEST_DEVICES=<i,j>` | `qwen4` test: the devices to load on (default: every usable one). |
| `VKLLM_TEST_WINDOW=<n>` | Loading: overrides the sliding-window size of every windowed layer (tests use it to make Gemma 3's and 4's ring caches wrap on short inputs; it changes the model's output, so not for real use). |
| `VKLLM_GPTOSS_OLD`, `VKLLM_GPTOSS_NEW` | `gptoss_compat` test: the two gpt-oss conversions to compare. |
| `VKLLM_TEMPLATE_DIR=<dir>` | `templates` test: directory of Ollama `*.template` files. |

## Config file

`$VKLLM_CONFIG`, else `$XDG_CONFIG_HOME/vkllm/config.json`
(`~/.config/vkllm/config.json`), or `%APPDATA%\vkllm\config.json` on Windows.
Every key is optional:

```json
{
  "models": ["/mnt/big/ollama"],
  "devices": "0,2",
  "split": [3, 1],
  "host": "0.0.0.0:11434",
  "num_ctx": 8192,
  "keep_alive": "30m"
}
```

`models` is written by `vkllm config models` and by `vkllm-ui`'s Models tab;
the rest by `vkllm-ui`'s Devices and Server tabs (or by hand).

## Where settings come from

First match wins:

| setting | `serve` | `run` / `bench` |
|---|---|---|
| devices | `--gpu`, `$VKLLM_DEVICES`, config `devices`, every GPU | `--gpu` (unless `auto`), config `devices`, every GPU |
| split | `--split`, `$VKLLM_SPLIT`, config `split`, speed-aware | `--split`, config `split` (only with `--gpu auto` and saved devices), speed-aware |
| context | request `num_ctx`, `--ctx`, `$OLLAMA_CONTEXT_LENGTH`, config `num_ctx`, by VRAM | `--ctx`, by VRAM (bench: fixed) |
| address | `--host`, `$OLLAMA_HOST`, config `host`, `127.0.0.1:11434` | |
| keep-alive | request `keep_alive`, `--keep-alive`, `$OLLAMA_KEEP_ALIVE`, config, `5m` | |
| model dirs | `--models`, `$VKLLM_MODELS`, config `models`, default | same |

The default model directory is `$XDG_DATA_HOME/vkllm/models`
(`~/.local/share/vkllm/models`), or `%LOCALAPPDATA%\vkllm\models`.

## Read-only model folders

Any model directory may be on a read-only drive or share (a drive mounted
read-only on Linux, a read-only drive letter or network share on Windows, or
a folder without write permission). Listing, `run`, `bench`, `inspect`,
`serve` and every API that only uses models work from it unchanged: vkllm
never writes to a model directory to run a model (the pipeline cache lives in
`$VKLLM_CACHE`).

Only the first directory is ever written to: `pull`, `cp`, `rm`, and the
server's `/api/pull`, `/api/create`, `/api/copy`, `/api/delete` and
`/api/blobs`. Before writing, vkllm checks the first directory (its `blobs`
folder if it has one) by creating and removing an empty
`.vkllm-write-test-<pid>-<n>` file; permission bits alone can't tell a
read-only mount. If that fails, the command or request fails with a message
that says how to fix it, and `serve` says `read-only here` in its first log
line. To keep downloading while models live on a read-only drive, put a
writable directory first:

```bash
vkllm config models ~/.local/share/vkllm/models /mnt/models   # downloads go to the first
```

or, in `vkllm-ui`, add the read-only folder: it goes after the current
download folder. Blobs present in the read-only folder are reused, so pulling
a model it already has only writes the manifest.

## GPU selection (`--gpu` / `-g`)

A spec is a comma-separated list; each part adds the devices it matches, in
order, without duplicates (`engine/src/devices.rs`):

| part | matches |
|---|---|
| `auto` or empty (whole spec) | every usable GPU; if there is none, the first usable device of any kind (e.g. lavapipe) |
| `all` | every usable non-CPU device |
| `cpu` | every usable CPU driver (lavapipe/llvmpipe) |
| a number | the device with that index in `vkllm devices` |
| anything else | devices whose vendor equals it (`nvidia`, `amd`, `intel`, `mesa`, case-insensitive), whose name contains it (case-insensitive: `1070`, `"arc a770"`), or whose UUID starts with it (4+ characters; stable across reboots and reordering) |

A part that matches nothing, or matches an unusable device, is an error. The
order of the spec is the order of the layer split (unless the speed-aware
placement moves the fastest device last, below). FLUX.2 [klein] uses only the
first device of the spec (default: the GPU with the most free VRAM); Z-Image is
placed across the spec's devices in order (default: every GPU, most free VRAM
first), see [Image generation](#image-generation).

## Layer splitting across GPUs

With one device, it holds everything. With several, each device holds a
contiguous range of layers and those layers' KV cache; the last device also
holds the output norm and output matrix. A forward pass runs the devices in
order and hands the hidden state (`n_tokens × n_embd` f32) to the next one
through host memory, so any mix of vendors works and nothing needs
peer-to-peer support. Because devices run one after another, time per token
is the sum of each device's share: spreading a model wider adds hand-offs, not
speed. While one device computes, the next one's commands are already being
recorded.

How the ranges are chosen (`engine/src/model.rs`):

1. **Explicit `--split`**: one value per selected device, all ≥ 0, at least one
   > 0. Layers are dealt out in order so each device's share of layer bytes
   (weights + KV cache) matches its share of the values; the last device takes
   whatever is left. A device whose range comes out empty is not used, except
   the last.
2. **Speed-aware (default with 2+ devices, no `--split`)**: at load each
   device's read rate is measured (F16 matrix-vector products over 32 MB,
   best of 6, at 1 and 4 rows per subgroup). If the fastest is more than 5%
   faster than the last device, it is moved to the end, because the output
   matrix is read every token. Then devices are filled fastest first, each up
   to 85% of its free memory (minus scratch, and minus the output weights on
   the last device). Devices within 5% of each other form a group; within a
   group only as many devices as needed are used (the output device first,
   then by free memory), sharing layers in proportion to free memory. Devices
   that get no layers are dropped, so a small model runs on the fastest GPU
   alone.
3. **Fallback by free memory**: if a device can't be timed (no GPU timestamps)
   or the model doesn't fit at 85%, layers are shared in proportion to each
   device's free memory after scratch (and the output on the last device).

## Memory: weights, KV cache and scratch buffers

Per device, in allocation order:

* **Weights**: each tensor in its quantized format, split into row chunks that
  fit one storage-buffer binding (≤ 1 GiB, and the device's limit); expert
  tensors are split into chunks of whole experts of at most one
  [allocation block](#allocation-blocks) (64 MiB). Some formats
  are repacked on upload (unaligned blocks unpadded; Q4_K and Q6_K widened with
  pre-multiplied scales, see [Q4_K and Q6_K layouts](#q4_k-and-q6_k-layouts)).
  Layer placement counts the widened sizes. Uploads go straight into mapped memory, or through a 32 MB
  staging buffer. If they don't fit in VRAM they go to host-visible system
  memory (computed on the GPU, slower) with a warning, unless `serve
  --no-host-memory`. The token embedding never goes to the GPU: one row per
  token is dequantized on the host. Tied output weights are uploaded once, to
  the last device. After loading, the OS is told to drop page-cache copies of
  the GPU-only tensors.
* **KV cache**: f16, laid out `[kv_head][slot][dim]`, one K and one V buffer
  per layer: `2 × n_head_kv × slots × head_dim × 2` bytes per layer, with that
  layer's own head count and size (Gemma 4's global layers differ from its
  sliding-window ones). `slots` is `n_ctx`, except for Gemma 3's and 4's
  sliding-window layers, which keep a ring of `window + n_batch` slots
  (position p in slot p mod slots) when that is smaller; see
  [ring caches](#ring-kv-caches-gemma-3-and-4). Nemotron-H's Mamba2 blocks
  have no KV cache but a fixed-size f32 state instead (`(d_conv − 1) ×
  (d_inner + 2 × n_group × d_state)` convolution inputs plus `d_inner ×
  d_state` scan values: 4.3 MB per block for nemotron-3-nano:4b, whatever
  the context), and its FFN blocks have neither. Qwen 4's Gated DeltaNet
  layers likewise keep a fixed f32 state (`(d_conv − 1) × (2 × key_dim +
  value_dim)` convolution inputs plus `n_v_head × head_dim²`: 2.2 MB per
  layer for qwen4:35b-a3b), its full-attention layers add the pooled QSA
  keys (`(n_ctx / 4 + 1) × 128` f32, 0.5 KB per 4 positions) to their KV
  cache, and its Engram layer keeps 9 positions of convolution history
  (0.3 MB); see
  [recurrent state](#recurrent-state-nemotron-h-qwen-4). With a
  [multi-token prediction head](#multi-token-prediction-nemotron-35) loaded,
  each Mamba2 block also keeps 4 snapshots of that state, and the head has a
  KV cache of its own. Falls back to system memory
  like the weights, with a warning (much slower, more so as the context
  fills; the [automatic context](#context-length-truncation-and-context-shift)
  avoids it).
* **Scratch** (per device, VRAM else system memory): activations for
  `n_batch` tokens (hidden state twice, Q, K, V, attention output, FFN gate and
  up; MoE models get router, expert-id, weight and per-expert buffers instead
  of gate/up, and the pairs listed by expert), an attention-scores buffer of `n_head × q_chunk × n_ctx` floats
  where `q_chunk` is as many queries as fit 64 MiB (at most `n_batch`), split
  outputs for flash decode, the logits on the last device, and on 8-bit devices
  an int8 copy of the widest input (for MoE models at least `expert_used_count ×
  expert_feed_forward_length`, the experts' down input) plus its scales. Nemotron-H adds Mamba2
  scratch: the in-projection (z, x, B, C and time steps), the convolution
  output and the scan output per token; a multi-token prediction head adds
  `n_batch` rows of hidden states, embeddings and its concatenated input, and
  logits for 5 rows. Qwen 4's hidden state is 4 streams wide, so its `x`
  and hand-off buffers are 4× the usual size, and it adds per token the
  stream mixers' normed streams and gates, the linear attention's
  projections, convolution output and recurrence output, the query/gate
  projection, the indexer's queries and keys, the Engram rows and gated
  values, plus block scores for one query chunk. `--batch` and `--ctx` are
  the levers: scratch grows with `n_batch`, the KV cache with `n_ctx`.
* **Host side**: input/output hand-off buffers, top-k selection buffers and
  penalty lists on the last device, and the rope frequency table. Qwen 4's
  Engram table (`per_layer_token_embd`, 14.1 GB in qwen4:35b-a3b) stays in
  the memory-mapped file: each token reads 16 rows of 88 bytes from it,
  and those pages are not dropped after loading, so the OS keeps the rows a
  conversation touches cached.

Dropping a model frees all of it; allocations are checked against the heap
budget (`VK_EXT_memory_budget`) first, so an oversized model fails cleanly.

### Allocation blocks

Buffers created together (a device's weights, its KV cache, its scratch) are
packed in order into `vkDeviceMemory` blocks (`gpu/src/memory.rs`): a new
block starts when the next buffer would push the current one past the block
size, 64 MiB by default and never more than the device's
`maxMemoryAllocationSize`. Each block is allocated at the size of what it
holds, so the block size wastes no memory; a buffer larger than it (a dense
weight chunk can be up to 1 GiB) gets a block of its own. A block is freed
when the last buffer in it is dropped.

Blocks were about 1 GiB until 2026-12. On the Windows server (four NVIDIA
cards, GTX 1070 and 1660 SUPER, driver 581.80), loading 20 GB models
(gemma4:31b, deepseek-r1:32b) across all four cards then killed a card on the
first copy into a fresh block, sometimes taking Windows down with it (bugcheck
0x10E, video memory manager). 256 MiB blocks loaded them cleanly until the
Q4_K/Q6_K blocks were widened on upload ([layouts](#q4_k-and-q6_k-layouts)),
which changed the block sizes and brought the failure back for gemma4:31b;
64 MiB blocks load it cleanly again, at the same speed, so 64 is the default
now. `VKLLM_BLOCK_MB=<MiB>` sets another size, e.g. `VKLLM_BLOCK_MB=1024`
for the old behaviour. Very small blocks mean many allocations, and drivers
cap their number (`maxMemoryAllocationCount`, often 4096).

Expert tensors (`ffn_*_exps`, 3-D) are split into chunks of whole experts of
at most one block (`ChunkLimits` in `engine/src/model.rs`; one expert per chunk
if a single expert is larger), so none gets a block of its own. Until
2026-12-02 each was one chunk up to 1 GiB, a block of 120 to 320 MiB per tensor.
Loading qwen3-coder:30b (qwen3moe) that way across the server's cards crashed
Windows twice (bugcheck 0x10E, parameter 0x36, "paging request failed"), and
with the [load trace](#finding-a-load-crash) on, twice lost the same GTX 1070
on its first copy, whichever card loaded first; gemma4:26b, which had loaded
the same way many times, crashed it once too. The same card took 5.5 GB of
deepseek-r1:14b in ≤ 64 MiB blocks without trouble. With block-sized expert
chunks qwen3-coder loads on every card order tried. A tensor of several
chunks costs one expert dispatch per chunk. The chunks write different
(token, expert) pairs' outputs, so the dispatches after the first skip the
barrier (`Recorder::dispatch_disjoint`), which keeps generation as fast as
with one chunk: in an interleaved run with the same layer placement,
gemma4:26b generated 38.2 and 37.6 tok/s against 37.0 and 36.8 with a barrier
per chunk, gpt-oss:20b 48.5 against 46.8; prompts were the same (261 and 213
tok/s). Against one chunk per tensor, measured that morning with the same
placement (pp512 267, tg128 37.6), gemma4:26b's prompts are about 2% slower
and generation is unchanged; that layout can't be run on the server any more
without risking a crash.

### Finding a load crash

`VKLLM_LOAD_TRACE=<file>` appends a line per step of a model load to `<file>`
and flushes it to disk before the next GPU operation, so the last line
survives a driver crash that takes the system down: each device's
allocation (buffer and block counts, largest block, heap usage and budget),
each tensor's upload (name, type, rows, size) and each staged copy, the
layer placement and the kernel timing at the end of each shard. It costs a
disk flush per line, so loads get slower; unset, it costs nothing. Run the
load detached from the terminal session so the process outlives it, e.g.
`VKLLM_LOAD_TRACE=trace.txt vkllm run <model> Hello -n 8 -v`.

## Context length, truncation and context shift

`n_ctx` 0 (the default) means: by total VRAM of the selected devices, like
Ollama: 4,096 tokens under 24 GiB, 32,768 under 48 GiB, 262,144 above, never
more than the model's training context, and at least 16. If the model and
that context's KV cache then don't fit in VRAM (each device's layers, KV
cache and scratch, plus the output on the last one, within 95% of its free
memory), the context is shrunk in steps of 1,024 to the largest that fits,
but not below 4,096 (`AUTO_CTX_MIN`), and a note says so:
`note: a 32768-token context doesn't fit in VRAM with this model; using 16384`.
Without this, deepseek-r1:32b on four 6–8 GB cards (32.6 GB in all) got a
32K context whose KV cache went to system memory, read over x1 PCIe risers
for every token: 1.9 tok/s over a 1,000-token reply instead of 8.4. An
explicit `--ctx` or `num_ctx` is kept as given; what doesn't fit then goes to
system memory with a warning (or fails with `--no-host-memory`).

A prompt that doesn't fit (`n_ctx` minus `min(num_predict, n_ctx/4)`, minus 1)
keeps its first `num_keep` tokens (default 4, at most half) and its end. When
generation fills the cache, the first `num_keep` tokens stay, the older half
of the rest is dropped and the remainder is recomputed at its new positions
(Ollama's context shift); generation then continues. `num_predict` ends it with
reason `length`.

## Ring KV caches (Gemma 3 and 4)

Gemma 4's sliding-window layers only ever look 1,024 positions back (Gemma 3's
512 for 270M and 1B, 1,024 from 4B up), so their caches hold
`min(n_ctx, window + n_batch)` positions as a ring: each batch writes
its keys before attending, and the extra `n_batch` slots keep every query's
window intact. For gemma4:31b at 32K context that is about 1.3 GB for the 50
sliding layers instead of 27 GB. Global layers keep the full context.

The ring has two consequences:

* the cache can only be rewound (a new prompt that diverges from the cached
  one, or a context shift) while the window of the new end is still in the
  ring: by at most `n_batch` tokens from the furthest position written.
  Further back, the whole prompt is recomputed (`Model::truncate` returns 0,
  and generation, including the context shift, starts again from there);
* snapshots (below) are off for these models.

## Recurrent state (Nemotron-H, Qwen 4)

Nemotron-H's Mamba2 blocks carry a state from token to token instead of a KV
cache: the last `d_conv − 1` inputs of the causal convolution and the scan's
`d_state` values per inner dimension. Qwen 4's Gated DeltaNet layers do the
same (the convolution's last inputs and a `head_dim × head_dim` matrix per
value head), and so do its Engram convolution history and the pooled QSA
block keys (see [Qwen 4](#qwen-4-hyper-connections-gated-deltanet-qsa-engram)).
It has the same size at any context
length (the pooled keys excepted), but it only moves forward:

* the cache can't be rewound at all. A prompt that shares a prefix with the
  cache and continues it reuses the cache; anything else (a diverging prompt,
  the same prompt again, which needs its last token re-run, or a context
  shift) recomputes from position 0 (`Model::truncate` returns 0). Chat turns
  usually diverge where the template drops the earlier turn's reasoning, so
  each turn re-reads the conversation, as with llama.cpp. The one exception
  is speculative decoding with a
  [multi-token prediction head](#multi-token-prediction-nemotron-35): its
  verification batches save the state after each row, so rejected drafts
  can be taken back (`Model::uncache`);
* snapshots (below) are off;
* a forward pass at position 0 starts from a zeroed state, so clearing the
  cache needs no other reset.

The attention blocks keep an ordinary full-length KV cache.

## KV-cache prefix reuse and snapshots

Each request reuses the longest prefix it shares with the tokens already in
the cache (at least one prompt token always runs, to produce logits). On top
of that, up to 4 earlier caches of 256+ tokens are kept aside as snapshots, so
a long chat survives short unrelated requests in between (Open WebUI's title,
tag and follow-up requests):

* before a prompt would discard 256+ cached tokens (or a snapshot is about to
  be restored), the current cache is saved, if it is 256+ tokens long;
* a snapshot is restored when it shares at least 32 more tokens with the
  prompt than the current cache does;
* snapshots covered by a longer one are dropped; past 4, the least recently
  used goes; each lives in VRAM, else system memory, else isn't kept;
* models with [ring caches](#ring-kv-caches-gemma-3-and-4) (Gemma 3 and 4)
  keep no snapshots and reuse a prefix only within the ring's reach; models
  with a [recurrent state](#recurrent-state-nemotron-h-qwen-4) (Nemotron-H, Qwen 4) keep no
  snapshots and reuse a prefix only when the prompt continues the whole cache;
* with [Llama 3.2 Vision](#llama-32-vision), a prefix counts past the image
  token only if it was computed with the request's image (or, for a request
  without one, the image the cross-attention caches hold); snapshots remember
  their image, and restoring one with another image re-runs the encoder.

## Kernel selection

Shaders are WGSL, compiled to SPIR-V by naga in `engine/build.rs` (one
variant per weight format, and per row count for the matrix-vector kernels).
Pipelines are cached on disk (`$VKLLM_CACHE`).

### Matrix-vector kernels and rows per subgroup

Single-token products (generation) use one subgroup per output row with
coalesced loads. Variants computing 2 or 4 rows per subgroup reuse each input
load and keep more loads in flight. At load, for every weight format the
device holds, the three variants are timed on a ~24 MB product (6 rounds); a
multi-row variant is kept only if it is at least 3% faster than one row. Wide
variants are only used for products with at least 64 workgroups; smaller ones
run one row. Without GPU timestamps nothing is tuned (one row).
`VKLLM_GEMV_ROWS` fixes the count instead.

### Prompt matmuls: large, small and 8-bit

For `n` tokens in a batch:

| condition | kernel |
|---|---|
| `n = 1` | matrix-vector (above) |
| 8-bit path on, `n > small_tokens`, `k % 32 = 0`, format in Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q6_K, MXFP4, Q8_A | `quantize_q8` (activations to int8, one scale pair per 32 values, like llama.cpp's Q8_1) then `mul_mat_q8` (64-row × 128-token tiles, packed int8 dot products) |
| `n ≤ small_tokens` (default 32, `VKLLM_SMALL_MATMUL`) | `mul_mat_small`, 128×32 tiles (a new chat turn after the cached prefix isn't padded to 128) |
| otherwise | `mul_mat`, 128×128 tiles with register prefetching |

The 8-bit path needs `shaderIntegerDotProduct`. It is on by default only where
`vkllm devices -v` says `accelerated` (NVIDIA Pascal and newer, for example).
Then, if the device has GPU timestamps, the load times both paths on a
2048×4096 × 512-token product (Q4_K, or another 8-bit format the model uses,
best of 3), and keeps the 8-bit path only if it is at least 3% faster.
`VKLLM_INT8` overrides all of that.

`mul_mat_q8` is generated by `tools/gen_mul_mat_q8.py` (its defaults give the
checked-in shader; `Q8_TILE_ROWS`/`Q8_TILE_TOKENS` in `kernels.rs` must match
the tile). 256 threads each keep 4 rows × 8 tokens of the tile in registers,
as separate variables, and two 32-value sub-blocks pass through shared memory
at a time. Each format's `quant8/` decoder gives a sub-block as int8 plus
(a0, a1, b) with weight = a·q + b (a0 for the first 16 values, a1 for the
rest), so offsets (Q4_K's minimums, Q4_0's −8) cost one multiply-add with the
activations' scaled sum, and only Q6_K, whose 16-value halves have their own
scales, needs two dot products per sub-block. The first version kept 8 × 8
outputs per thread: on a GTX 1070 (Pascal) that ran out of registers and was
2.4× slower than the float kernel, so the load-time timing turned the 8-bit
path off there. With 4 × 8 it is about 2.1× faster than float on a 1070 and
1.7–2.0× on a GTX 1660 SUPER (`matmul_speed` probe below, 4096² × 512 tokens),
and so on for both. pp512 on one card, driver 581.80, before → after: GTX
1070 llama3.2:1b 1586 → 2932 tok/s, qwen2.5:7b 264 → 503, nemotron-3-nano:4b
412 → 889 (with the Q5_0 decoder and the faster scan below); GTX 1660 SUPER
llama3.2:1b 2080 → 2347, qwen2.5:7b 407 → 428, nemotron-3-nano:4b 485 → 904.
Through `serve` on the GTX 1070 that Ollama's single-card numbers used, a
~530-token prompt went 1391 → 2361 tok/s on llama3.2:1b (64% of
llama.cpp's CUDA speed there, from 37%) and 244 → 434 on qwen2.5:7b (77%,
from 43%). A batch still pays for whole tiles: on that card llama3.2:1b
takes 41 ms for 16 or 32 tokens (`mul_mat_small`), 45 ms for 33, 54 ms for
128 and 178 ms for 512, so a 528-token prompt (512 + 16) costs 27% more than
a 512-token one, and a short chat turn costs nearly as much as 128 tokens.

Mixture-of-experts prompts take the same path per expert: `moe_sort` (one
workgroup) lists the batch's (token, slot) pairs by expert, and
`mul_mat_id_q8` (generated by the same script with `ID` 1) runs one grid
layer per expert of a weight chunk over that expert's pairs, gathering the
int8 input rows through the list and writing each pair's output row. A
dispatch covers the most pairs an expert can get (the batch's tokens); tiles
past an expert's pairs exit at once and token columns past them are skipped.
Gate and up share one quantized copy of the input. Single tokens, formats
without an 8-bit decoder (F16, BF16 and other K-quants) and devices without
the 8-bit path keep `mul_mat_vec_id`, one matrix-vector product per pair.

### Pipelined prompts across devices

Devices run one after another, so a plain prompt batch keeps only one GPU busy
at a time. With 2+ devices, `eval_top` (the prompt path for `run`, `serve` and
`bench`) cuts a prompt longer than one micro-batch into micro-batches of
`VKLLM_PIPELINE_CHUNK` tokens (default 128, or 256 for mixture-of-experts
models). Then it runs them in waves: in wave w, device i computes micro-batch
`w − i`, all active devices are submitted together, and after they all finish
each one's output is handed to the next device. Each device still sees its micro-batches in position order,
so KV caches (ring caches included) are written exactly as in the plain path.
Greedy outputs match the plain path. On gemma4:31b over 4 GTX 10/16-series
cards, pp512 went from 25 to 53 tok/s with this alone, and to 101 together
with the 8-bit timing above. For dense models 128-token micro-batches beat
64, 96, 192 and 256. Mixture-of-experts models spread each micro-batch over
many experts, so 256 tokens give each expert twice the tokens per pass over
its weights: with each model's default GPUs, pp1024 went 603 → 727 tok/s on qwen3-coder:30b,
667 → 810 on gpt-oss:20b, 565 → 709 on nemotron-cascade-2:30b and 593 → 610
on gemma4:26b (pp512: +8%, +13%, +12% and −2%).
`eval` (all logits) and `embed` keep the plain path.

### Attention: flash prefill and flash decode

* **Prompts (`n > 1`)**: with 64-, 128- or 256-wide heads, `flash_prefill`
  (`_d64`, plain, `_d256`) reads the f16 cache in 64-query × 64-key tiles with
  an online softmax, handling sliding windows, ring caches (position p in
  slot p mod slots), attention sinks and GQA, and never writes a scores
  matrix. The 256-wide variant stages 8 keys of V per slab instead of 16 so
  its shared memory stays at the 128-wide kernel's 42 KB; it serves Gemma 3
  and Gemma 4's sliding-window layers (on the Radeon iGPU: gemma3:270m pp2048
  695 → 915 tok/s, gemma3:4b pp1024 37.7 → 44.0, gemma4:12b pp1024 8.8 →
  9.5). Other head sizes (Gemma 4's 512-wide global layers) or
  `VKLLM_FLASH_ATTN=0` use `attn_scores` → `softmax` → `attn_values` over
  query chunks that fit the scores buffer.
* **One token**: with head sizes that are a multiple of 8 and at most 512,
  `flash_decode` does scores, softmax and values in one pass. The visible
  positions (the window, for sliding-window layers) are cut into splits of
  64+ positions, enough to give ~64 workgroups, and `flash_decode_merge`
  combines them (no merge with one split). `VKLLM_FLASH_DECODE=0`, or other
  head sizes, use the three-kernel path with the values split over positions
  and `attn_merge`.
* Q/K norms (Qwen3, Gemma), RoPE, the value norm (Gemma 4) and the KV-cache
  write are one kernel (`qk_rope_store`) per layer.
* A workgroup takes 8 query heads of a KV head; heads wider than 256 use the
  `_rep4` variants of `attn_scores`, `attn_values` and `flash_decode`, with 4.

### Prompts and output of Gemma 4

* Ollama's template for Gemma 4 is a bare `{{ .Prompt }}` (Ollama renders it
  in Go code), so vkllm uses the GGUF's Jinja template whenever the Go
  template is only `{{ .Prompt }}` and the GGUF has one. `think` sets the
  template's `enable_thinking`; without it, the prompt closes an empty thought
  channel.
* Output is generated with special tokens visible and split by the Gemma 4
  parser (`parser` `gemma4` in the model config, or architecture `gemma4`):
  `<|channel>thought…<channel|>` is reasoning, `<|tool_call>call:NAME{…}<tool_call|>`
  a tool call (arguments converted from Gemma's notation to JSON).
  `<turn|>` and `<|tool_response>` end generation.

### Gemma 3

Architecture `gemma3` (270M, 1B, 4B, 12B, 27B; text only, the vision
projector of 4B and up is a separate file vkllm doesn't load), as in
llama.cpp's `gemma3.cpp`:

* five sliding-window layers per global one (layer l is global when
  `(l + 1) % 6 = 0`, or every n-th for a numeric `sliding_window_pattern`, or
  as listed by a boolean one), with [ring caches](#ring-kv-caches-gemma-3-and-4)
  on the windowed layers;
* windowed layers use RoPE base `rope.freq_base_swa` (Ollama's older files:
  `rope.local.freq_base`; default 10,000) and no rope scaling; global layers
  use `rope.freq_base` (default 1,000,000) with the file's linear scaling
  (factor 8 from 4B up). NeoX-style rotation, per-head q/k RMS norms;
* embeddings × √n_embd, RMS norms after attention and after the FFN (before
  each residual add), GELU (tanh) GLU, tied output, no logit softcap unless
  the file sets `final_logit_softcapping`;
* attention scale 1/√head_dim, except the 27B (62 layers), which scales by
  `query_pre_attn_scalar` = n_embd / n_head = 168 (1/√168) like llama.cpp;
* the vocabulary is SentencePiece (`tokenizer.ggml.model` `llama`, merged by
  score) with no dummy space prefix: Ollama's 4B+ conversions don't set
  `add_space_prefix`, so vkllm defaults it to off for every `gemma*`
  architecture. Ordinary text tokenizes exactly as llama.cpp's Gemma 4 test
  vectors (the two vocabularies share their ordinary pieces);
* prompts use Ollama's Go template (`<start_of_turn>user … <end_of_turn>`);
  `<end_of_turn>` ends generation.

### Nemotron-H (Mamba2 hybrid)

Architectures `nemotron_h` (nemotron-3-nano:4b) and `nemotron_h_moe`
(nemotron-cascade-2:30b, nemotron-3.5-lightning), as in llama.cpp's `nemotron-h.cpp` and
`mamba-base.cpp` (`engine/src/model/hybrid.rs`). Every block is
`x += mixer(rms_norm(x) · attn_norm)` with exactly one mixer, told apart by
the per-layer metadata: no KV heads and no FFN width is a Mamba2 block, KV
heads is attention, an FFN width is an FFN.

* **Mamba2**: `ssm_in` projects to z, x, B, C and one time step per SSM head.
  `ssm_conv` runs the causal depthwise convolution over x, B and C (bias,
  SiLU), one thread per channel walking the batch's tokens; `ssm_scan` runs
  the selective scan, `s = s · exp(softplus(dt + dt_bias) · A) + B · x · dt`,
  `y = C · s + D · x`, with one subgroup per inner dimension holding its
  `d_state` values in registers (up to 128, with subgroups of 8+ lanes) and a
  subgroup sum per token, so tokens need no barriers. Where `head_dim` is a
  multiple of 4 and `d_state` at most 4 × the subgroup size (nemotron: 64 and
  128 with 32 lanes), `ssm_scan_r4` instead gives each subgroup four inner
  dimensions of one head: they share the time step and B and C, so each
  token's softplus/exp and B, C loads are paid once per four rows and the
  four sums overlap (2.9× faster scans, nemotron-3-nano:4b pp784 on a GTX
  1070 667 → 819 tok/s, identical greedy output). `ssm_norm` gates with
  `silu(z)` and RMS-normalises each of the `n_group` groups; then `ssm_out`.
* **Attention**: GQA without positional encoding (no RoPE), optional biases,
  the usual flash prefill / flash decode kernels.
* **FFN**: `down(relu(up(x))²)` (no gate; `glu` mode 3), optional biases.
* **Mixture of experts** (`nemotron_h_moe`): router weights are
  `sigmoid(logit)`; `moe_route_sigmoid` picks the `expert_used_count` experts
  with the highest weight plus the layer's `exp_probs_b` selection bias, then
  divides their unbiased weights by their sum (`expert_weights_norm`) and
  multiplies by `expert_weights_scale` (2.5 for nemotron-cascade-2). Each
  expert is an ungated ReLU² MLP; a shared ReLU² expert is added. Grouped
  routing (`expert_group_count` > 1) and latent MoE projections (Nemotron 3
  Super) are refused at load.
* A multi-token prediction block after the trunk (`nextn_predict_layers`,
  nemotron-3.5-lightning) drafts tokens for speculative decoding; see
  [multi-token prediction](#multi-token-prediction-nemotron-35).
* The tokenizer is Mistral's Tekken vocabulary: the Nemotron 3 files say
  pre-tokenizer `default`, but the model's tokenizer.json splits with the
  `tekken` rule, so vkllm uses that for these architectures; Nemotron 3.5's
  files say `pixtral`, which llama.cpp also maps to `tekken`. Letters in the
  rule's lookaheads include combining marks (`[\p{L}\p{M}]`), as in
  llama.cpp.
* The files carry no chat template and Ollama renders the prompt in code
  (renderer and parser `nemotron-3-nano`). vkllm ports the renderer
  (`engine/src/prompt/nemotron.rs`): ChatML turns, a system turn first with
  the tool list, `<think>` blocks emptied on turns before the last user
  message, tool results as `<tool_response>` blocks in a user turn; the prompt
  ends `<|im_start|>assistant\n<think>\n` (thinking, the default and with
  `/think`) or `…<think></think>` (`think: false` or `/no_think`). Tool
  parameters are listed in key order (Ollama keeps the request's order).
  Output is split at `</think>`; tool calls are Qwen3-Coder XML
  (`<tool_call><function=NAME><parameter=ARG>…`), turned into JSON arguments
  (a value that parses as a JSON number, boolean, object or array becomes
  one, anything else stays a string). The server reports the `tools` and
  `thinking` capabilities for the `nemotron-3-nano` and `nemotron-3.5-nano`
  parsers.
* Nemotron 3.5 models (nemotron-3.5-lightning) embed a Jinja chat template
  and their Ollama template is a bare `{{ .Prompt }}`, but their Ollama
  config names the renderer `nemotron-3.5-nano`, which then wins over the
  Jinja template, as in Ollama (a config's `nemotron-3-nano` does the same;
  a usable Go template still comes first). The 3.5 renderer differs in three
  ways: only the request's `think` switches thinking (`/think` and
  `/no_think` are ordinary text, and system and user messages are kept
  as written, untrimmed); `think: "medium"` appends `\n\n{reasoning effort:
  efficient}` to the last user message; and an earlier assistant turn's
  reasoning is written `<think>\n{reasoning}</think>{content}`.
* See [recurrent state](#recurrent-state-nemotron-h-qwen-4) for what the Mamba2
  state means for prompt caching.

### Qwen 4 (hyper-connections, Gated DeltaNet, QSA, Engram)

Architecture `qwen4exp` (Ollama's `qwen4`, e.g. qwen4:35b-a3b), written
following llama.cpp's `src/models/qwen4exp.cpp` and checked against
Transformers' `qwen4_exp` modelling code (`engine/src/model/qwen4.rs`).
Text only: the image encoder and the multi-token prediction block
(`blk.{n_layer}`) are left on disk.

* **Hyper-connections**: a token's hidden state is `hyper_connection.count`
  (4) residual streams of `n_embd`, which start as copies of the embedding
  and are what crosses devices. Each layer's two sub-blocks sit between a
  mixer and a combine. The mixer (`hc_norm`, `hc_split`, `hc_pre`) RMS-norms
  every stream with its own weight row, projects all streams down to
  `hyper_connection.low_rank` (256, scaled by 1/4, SiLU) and back up to one
  gate per stream and channel, and feeds the sub-block the mean over the
  streams of the normed stream times the sigmoid of its gate. The same down
  projection (`hc_*_down_inject`, or a separate `hc_*_inject`) gives each
  stream an injection logit, and the combine (`hc_post`) adds the sub-block
  output to every stream weighted by `2 · sigmoid(logit / 4)`. The final
  mixer (`output_hc_*`, no injection) is the output norm.
* **Gated DeltaNet** (3 layers of 4, `attention.recurrent_layers`): one
  projection gives q, k, v and the gate z (`attn_qkv_gate`, or `attn_qkv`
  and `attn_gate`), another beta and alpha per value head
  (`ssm_beta_alpha`). `ssm_conv` runs the causal convolution over q, k and
  v (no bias, SiLU); `gdn_prep` L2-normalises the q and k heads and turns
  beta into `sigmoid(beta)` and alpha into the decay `softplus(alpha +
  dt_bias) · A`; `gdn_scan` runs the delta rule per value head (`S ·=
  exp(decay)`, `S += k ⊗ (v − S·k) · beta`, `y = S·q / √head_dim`), one
  subgroup per state row holding its 128 values in registers, value head h
  reading query/key head `h mod n_k`; `gdn_norm` RMS-norms each head and
  gates it with `sigmoid(z)` (Qwen 3.5 uses SiLU there); then `ssm_out`.
* **Gated attention** (every 4th layer): `attn_q` gives each head its query
  and an output gate (`attn_gate` mode 0 takes the queries apart), q and k
  get per-head RMS norms and rotary embedding on their first 64 of 256
  values (the file's IMRoPE sections reduce to NeoX pairs for text), and
  the output is multiplied by the gate's sigmoid before `attn_output`.
* **QSA** (`attention.indexer.*`, `attention.compress_ratios`): a query
  attends to the `top_k / 4` (512) best blocks of 4 positions plus its own
  incomplete block. Each layer keeps one pooled key per complete block
  (`qsa_pool`: the mean of the block's raw indexer keys, RMS-normed and
  rotated to the block's first position) and the raw keys of the last 4
  positions. While a query sees at most 512 complete blocks (positions
  below 2048), that is exactly causal attention, and the flash kernels run.
  Past it, the scores path runs instead, with `qsa_score` (`Σ_heads
  relu(q_h · K_block) / √128` over the 4 indexer heads), `qsa_select` (a
  radix select of each query's 512th-best score) and `qsa_mask` (dropping
  the other blocks' positions) between the scores and the softmax.
* **Mixture of experts**: softmax routing over 256 experts, the best 8
  renormalised, SwiGLU experts (`ffn_gate_exps` and `ffn_up_exps`, or a
  fused `ffn_gate_up_exps`), plus a shared SwiGLU expert gated per token by
  `sigmoid(ffn_gate_inp_shexp · x)`.
* **Engram** (`ple.*`, layer 1): before the layer's mixers, every token's
  2- and 3-grams of token ids (`ple.ngram_size` 3, 8 heads per length) are
  hashed on the host into rows of `per_layer_token_embd` (a missing
  predecessor or an end-of-sequence token cuts the n-gram as llama.cpp
  does), read from the memory-mapped table and dequantised; the rows go
  through a key projection (4 streams) and a value projection, each
  stream's gate is `sigmoid(sign(s) · √|s|)` of its normed key · normed
  stream / √n_embd (`ple_gate`), and the gated values plus a SiLU dilated
  causal convolution over them (`ple_conv`, 4 taps 3 positions apart) are
  added to the streams.
* The tokenizer is Qwen's 248K vocabulary with the `qwen4` pre-tokenizer,
  which llama.cpp splits like `qwen35` (letters with their combining
  marks).
* Ollama renders the prompt in code (renderer and parser `qwen4`; the
  GGUF's Jinja template is "for compatibility only"). vkllm ports the
  renderer (`engine/src/prompt/qwen4.rs`) and uses it for `qwen4exp`
  models without a usable Go template: a first system turn `Reasoning
  effort is set to {effort}.` with the tool list, where `think` sets the
  effort (`high` by default; `false` gives `off`; `low`, `high`, `xhigh`
  and `off` as strings), then one ChatML turn per message, assistant turns
  as `<think>{reasoning}</think>{content}` plus Qwen3-Coder XML tool
  calls, tool results as `tool` turns; the prompt ends
  `<|im_start|>assistant\n<think>` (`<think></think>` at effort `off`).
  Tool results keep their order (vkllm's messages carry no call ids) and
  tool schemas list their properties in key order. Output is split at
  `</think>` and tool calls are parsed as for Nemotron-H; the server
  reports `tools` and `thinking` for the `qwen4` parser. `<think>`,
  `</think>`, `<tool_call>` and `</tool_call>` are control tokens in this
  vocabulary, so the output format for the `qwen4` parser (or a
  `qwen4exp` file without one), `OutputFormat::Qwen4`, keeps control
  tokens' text in the generated text, as harmony and Gemma 4 do, and is
  otherwise parsed like plain text.
* **Accuracy**: every Qwen 4 kernel matches CPU math on random data
  (`engine/tests/qwen4_kernels.rs`), and on two prompts (451 and 3356
  tokens) the greedy continuation equals llama.cpp's CPU run. The logits
  differ from llama.cpp's by up to about a seventh of their range (a fiftieth
  on average), because this model amplifies rounding through its layers:
  vkllm's own 8-bit and float prompt matmuls (`VKLLM_INT8=1` / `0`) differ
  from each other by about as much, and against an exact (f64)
  computation of layer 0, vkllm's 8-bit run is closer than llama.cpp's.
  Batch sizes agree within 0.0007 on the float path.
* **Speed** (2× Tesla P40, `vkllm bench qwen4:35b-a3b --gpu 1,2`, layers
  0..20 and 20..40): 565 tokens/s prompt processing (pp512) and 32.8
  tokens/s generation (tg128); loading takes about 45 s.
* See [recurrent state](#recurrent-state-nemotron-h-qwen-4) for what the
  recurrent layers mean for prompt caching.

### Llama 3.2 Vision

Architecture `mllama` (llama3.2-vision:11b), following Meta's reference
implementation for the text model and transformers' `MllamaVisionModel` for
the image encoder (`engine/src/model/cross.rs`, `engine/src/vision.rs`).
Ollama's file holds both, beside each other.

* **Text model**: Llama 3.1 8B's 32 layers with 8 cross-attention layers
  between them (the file's `cross_attention_layers`, 3, 8, …, 38). A
  cross-attention layer has no self-attention and no RoPE:
  `x += tanh(attn_gate) · Wo · attention(q_norm(Wq · rms(x)), K, V)`, then
  `x += tanh(mlp_gate) · down(silu(gate · rms(x)) · up · rms(x))`, where K and
  V are `k_norm(Wk · s)` and `Wv · s` of the image's states `s`, grouped heads
  as in the other layers. They are computed once per image into the layer's
  cache (f16, 1024 values per image token: about 210 MB for the eight layers
  at 6404 tokens). Tokens before the image token, and every token of a prompt
  without an image, pass through these layers unchanged, as in Meta's code.
  Prompts use flash prefill and flash decode with the image's tokens as keys
  (no causal mask).
* **Image preprocessing** (transformers' `MllamaImageProcessor`): the image
  (transparency over white) is fitted without distortion into the best canvas
  of up to four 560×560 tiles (1×1, 1×2, 1×3, 1×4, 2×1, 2×2, 3×1, 4×1: the
  smallest upscale, else the least downscale; images between one tile and the
  canvas aren't resized), resized bilinearly with antialiasing, padded black at
  the bottom and right, normalised with CLIP's mean and deviation and cut into
  tiles row by row.
* **Encoder**: per tile, 1600 patch embeddings (14×14, one matrix product)
  after a class token, the aspect ratio's pre-tile embedding on the patches,
  the position and per-tile position embeddings; a LayerNorm, padding to 1608
  tokens per tile; 32 local layers (LayerNorm, 16 heads of 80, exact-GELU MLP,
  with biases), a LayerNorm, the post-tile embedding, and 8 global layers with
  gated attention and MLP. All four tiles run, missing ones from zero pixels:
  real tokens see every token, padding tokens (each tile's last 7, missing
  tiles) only real ones, as transformers' mask does. The projector maps each
  real token's final state next to the inputs of local layers 3, 7, 15, 23 and
  30 (7680 values) to 4096; only the image's own tiles (1601 tokens each) go
  to the text model.
* **Gates**: Ollama's converter stores the encoder's gates already through
  tanh (the position embedding's as 1 − tanh, so the two position gates add up
  to 1, which the loader checks), so they are used as stored; the text model's
  cross-attention gates are raw and go through tanh at load.
* **Memory and speed**: the encoder lives on the device with the output
  matrix, with its weights (about 1.5 GB, mostly F16) and four tiles'
  activations (about 0.5 GB). On a GTX 1660 SUPER one image takes about
  10 s in the encoder and 1 s for the cross-attention keys and values; it runs
  when the image token is first evaluated and not again for the same image
  (images are told apart by a hash of their bytes).
* **Prompts**: as in Ollama, the image goes with the latest message that has
  one, as `<|image|>` before its text (unless the text has the tag already),
  and images of earlier messages are dropped: one image per conversation. A
  message with two images, or a prompt with two image tokens, is refused.
  `/api/generate` takes `images` the same way (the tag goes before the
  prompt). `/api/show` and loaded models report the `vision` capability.

### Q4_K and Q6_K layouts

The matrix-vector kernels for the K-quants were limited by their decoding
arithmetic, not by memory (on a GTX 1070, Q4_K read at 170 GB/s and Q6_K at
155, where Q8_0 reaches 220). So both are widened on upload with their scale
products precomputed (`engine/src/repack.rs`):

* **Q4_K** (144 → 160 bytes per block): eight words, one per 32-element
  sub-block, each holding the f16 pair (d·scale, dmin·min), then the 128 bytes
  of nibbles. A weight is `D·q − M`.
* **Q6_K** (210 → 224 bytes): the 128 bytes of low nibbles and 64 of high bits
  as in the file, then the sixteen products d·scale as f16. A weight is
  `(q − 32)·D`.

The products are rounded to f16 (≤ 2⁻¹¹ relative, far below the quantization
step). Measured with the `bandwidth` test: GTX 1070 Q4_K 170 → 193 GB/s, Q6_K
155 → 169; GTX 1660 SUPER Q4_K 234 → 259, Q6_K 208 → 230 (GB/s of file
bytes, so per-weight speed). qwen2.5:7b on the 1660 SUPER generated 41.5
tok/s instead of 38.0. VRAM for those tensors grows by 11% (Q4_K) and 7%
(Q6_K).

### Gemma 4 mixture of experts (26B-A4B)

`gemma4:26b` layers run a dense GELU MLP and a 128-expert MoE (top 8) side by
side (`Ffn::Gemma4Moe` in `engine/src/model.rs`, after llama.cpp's
`gemma4.cpp`). With x the residual after attention:

* dense: `norm₁(down(gelu(gate·h) ⊙ up·h))`, h = `norm(x; ffn_norm)`,
  norm₁ = `post_ffw_norm_1`;
* router: logits = `ffn_gate_inp · (rms(x) ⊙ ffn_gate_inp.scale) / √n_embd`,
  softmax, top 8, renormalised; each pick's weight is then multiplied by its
  expert's `ffn_down_exps.scale` (`moe_wscale`);
* experts read `norm(x; pre_ffw_norm_2)`; `ffn_gate_up_exps` holds each
  expert's gate rows then its up rows, which `glu_fused` combines with GELU;
  their weighted sum is normed with `post_ffw_norm_2`;
* the layer adds `norm(dense + experts; post_ffw_norm)` to x, then applies
  `layer_output_scale`.

On four GTX 10/16-series cards: 38.7 tok/s generation and 277 tok/s at pp512.

### Speculative decoding with Gemma 4's draft model

Ollama ships Gemma 4 with a small multi-token-prediction draft model (the
manifest's `application/vnd.ollama.image.draft` layer, GGUF arch
`gemma4-assistant`: 4 layers, 1024 wide, about 470M parameters). When the
model has one, `run` loads it onto the last device (`Model::load_draft`, code
in `engine/src/model/draft.rs`, after llama.cpp's `gemma4-assistant.cpp` and
`common/speculative.cpp`):

* The draft has no key/value projections. Its sliding-window layers read the
  main model's last sliding-window layer's cache, and its global layer the last
  global layer's, so both must be on the last device.
* One draft step takes `[main embedding of the previous token × √n_embd ;
  h]`, projects it to 1024 (`nextn.pre_projection`), runs the 4 layers with
  queries rotated at one fixed position (where the first drafted token will
  go; every step of a round reuses it), and picks the top token from the
  draft's own tied embedding (no softcap). `h` is the main model's
  final-normed hidden state for the first step and the draft's
  `nextn.post_projection(output_norm(x))` after that.
* A round drafts `VKLLM_DRAFT` tokens, runs the previous token
  plus the drafts through the main model in one batch, and samples every row
  as usual (`Model::verify_rows`, penalties applied on the host by
  `Sampler::penalize_top` to the top `k` + `repeat_last_n` candidates, which
  is exact). Drafts are kept up to the first one that differs from the
  model's own pick, and that pick is kept too, so the output has exactly the
  plain distribution (greedy output is identical). The cache is cut back past
  the rejected drafts.
* It's off for JSON output and for penalties that can raise a logit.
* Verify batches (2 to 8 tokens) use `mul_mat_vec_mt`, a matrix-vector kernel
  that reads each weight once for up to 8 tokens, 2 rows per subgroup (with
  the batched matmul, a 4-token verify on gemma4:31b took 1.1 s, now 0.36 s;
  one token takes 0.125 s).
* `run` and `serve` keep room for the draft on the last device when placing
  layers (`LoadOptions::reserve_last`, from `draft_reserve`).

Default: with `VKLLM_DRAFT` unset it drafts 3 tokens at temperature ≤ 0.5
and is off above that. Measured on gemma4:31b over 4 GTX 10/16-series cards
(power-capped), 150 tokens:

| drafts | greedy code | acceptance | prose, temperature 1 | acceptance |
|---|---|---|---|---|
| off | 8.0 tok/s | | 8.1 tok/s | |
| 2 | 9.5 | 85% | 7.5 | 58% |
| 3 | 10.1 | 81% | 7.6 | 54% |
| 4 | 9.6 | 72% | 5.6 | 31% |

On gemma4:26b the main model is so fast that drafting doesn't pay
(22 vs 38 tok/s at temperature 0 before the verify kernel). On prose it
doesn't pay at temperature 0 either: in the
[Ollama comparison](../README.md#vkllm-vs-ollama) (2026-12-02, uncapped,
256 tokens of an essay), the default 3 drafts gave 32.5 tok/s on gemma4:26b
against 38.3 without them, and 7.4 against 8.1 on gemma4:31b. Each draft step
costs about 3.4 ms. `run -v` prints the acceptance rate, and
`VKLLM_DRAFT_TIMING=1` prints the time spent drafting and verifying.

### Multi-token prediction (Nemotron 3.5)

nemotron-3.5-lightning is nemotron-cascade-2's layout (`nemotron_h_moe`, 52
blocks) plus one multi-token prediction ("NextN") block stored after them:
`block_count` is 53, `nextn_predict_layers` 1, and the per-layer arrays
cover the extra block (2 KV heads, an expert width). vkllm loads it onto the
last device, beside the output matrix, and drafts tokens with it for
speculative decoding (code in `engine/src/model/mtp.rs`, after llama.cpp's
`nemotron-h-moe.cpp` `graph_mtp` and Ollama's runner):

* From the trunk's final-normed hidden state `h` at position p and the
  embedding of the token at p + 1, the head predicts the token at p + 2:
  `x = eh_proj · [rms(embedding) · enorm ; rms(h) · hnorm]`, an attention
  block without positional encoding and with its own KV cache, a
  mixture-of-experts block like the trunk's (sigmoid routing, shared
  expert), then `h' = layer_norm(x) · shared_head_norm` (mean-centred, no
  bias, epsilon `attention.layer_norm_epsilon`) and the trunk's output
  matrix.
* Its KV cache holds one entry per pair, slot p for (hidden state of
  position p, token at p + 1), as in training; the first token has none.
  Every batch the trunk runs (prompt, single token, verification) also runs
  the head over the batch's new pairs, without the output matrix, so the
  cache keeps up; the last row's hidden state waits for the next token.
* A round drafts n tokens: the first from that waiting hidden state and the
  token just sampled, each further one from the head's own `h'` and its
  previous draft. The trunk verifies the token and its drafts in one batch,
  exactly as with Gemma 4's draft model (the sampling distribution is
  unchanged and greedy output is identical).
* The Mamba2 states only move forward, so a verification batch also saves
  each Mamba2 block's convolution window and scan state after every row but
  the last: it runs `ssm_conv_snap`, `ssm_scan_snap` or `ssm_scan_r4_snap`,
  variants compiled from the same shaders with their `//!if snap` blocks
  (every other batch runs the plain kernels, which have no snapshot code).
  Rejected drafts are taken back by restoring the state after the last
  accepted row at the start of the next batch; the head's pairs past that
  row are overwritten. That caps a round at 4 drafts (`MTP_MAX_DRAFT`, the
  snapshots each Mamba2 block keeps).
* **Opt-in**: `run` and `serve` load the head only when `VKLLM_DRAFT` is 1
  or more (`LoadOptions::nextn`, from `nextn_from_env`); otherwise the model
  runs like nemotron-cascade-2 and the head's weights (about 1.1 GB), KV
  cache, scratch and state snapshots aren't allocated. With the head
  loaded, `VKLLM_DRAFT` sets the drafts per round (it wins over the
  request's `draft_num_predict` option, which nemotron-3.5-lightning's Ollama
  parameters set to 2, so Ollama drafts 2 at every temperature). Drafting
  is off for JSON output and for penalties that can raise a logit, as with
  Gemma 4.
* Memory on the last device: the head's weights count with the output
  weights when layers are placed; its KV cache is `2 × 2 × n_ctx × 128 × 2`
  bytes (1 KiB per position); each Mamba2 block keeps 4 snapshots of its
  state.
* Heads with their own embedding (`nextn.embed_tokens`) or output matrix
  (`nextn.shared_head_head`), and more than one prediction block, are
  refused at load.

Why it's opt-in: measured on two Tesla P40s (layers split 27/25 with the
head, 26/26 without), 256 tokens, code prompt at temperature 0 and prose
at temperature 1 (top_p 0.95); the mean of 2 or 3 runs where repeated
(runs differ by up to 0.7 tok/s):

| `VKLLM_DRAFT` | code, temp 0 | acceptance | prose, temp 1 | acceptance |
|---|---|---|---|---|
| unset or 0 (no head) | 47.7 tok/s | | 47.4 tok/s | |
| 1 | 49.1 | 88% | 43.7 | 69% |
| 2 | 48.6 | 77% | 45.3 | 66% |
| 3 | 48.6 | 72% | 40.8 | 55% |
| 4 | 46.0 | 64% | 35.0 | 43% |

A draft step costs about 2.9 ms (mostly the 131072-row output matrix), but
the verification batch is what eats the gain: one token takes about 21 ms,
2 rows 35 ms, 3 rows 46 ms, 4 rows 56 ms and 5 rows 67 ms, because every
row routes to 6 of 128 experts of its own and each (row, expert) pair reads
that expert's weights again. Computing the rows that picked the same expert
together, so the expert is read once, didn't help: the rows of a
verification batch rarely share an expert, and the extra bookkeeping made
speculative decoding on gemma4:26b about 6% slower. With the head loaded,
`bench` (which never drafts) gave pp2000 830 instead of 907 tok/s and
tg128 45.9 instead of 47.7: the head's catch-up runs one more attention
and expert block over every token.

### Sampling on the GPU

Sampling order (`engine/src/sampler.rs`, like llama.cpp): repetition, frequency
and presence penalties over `repeat_last_n`, top-k, typical-p, top-p, min-p,
temperature, weighted draw (temperature 0: greedy). When `top_k` is between 1
and 256 (or sampling is greedy), the penalties and top-k run on the GPU and
only the candidates are read back. `top_k` 0 or above 256, JSON output
(`format`), or `VKLLM_CPU_SAMPLING` read every logit instead.

### Split submissions

A forward pass is cut into several queued submissions of about 40 GFLOP each
(estimated per layer; very large layers are also split between attention and
FFN), so no single GPU job runs long enough to trip driver hang detection
(amdgpu resets the GPU after a few seconds). Image models use 100 GFLOP pieces.
With several devices, the next device's pieces are held back until its input
has arrived.

## Image generation

Two Ollama image pipelines run (`model_index.json`'s `architecture`;
`engine/src/image/`):

| model | pipeline | weights | devices |
|---|---|---|---|
| `x/flux2-klein:4b` | `Flux2KleinPipeline` | MLX int4 → Q4_1 (text encoder, transformer), VAE f32 | one: the first of `--gpu` (or the server's devices), else the GPU with the most free VRAM |
| `x/z-image-turbo` (`:latest` = `:fp8`, 12.8 GB; `:bf16`) | `ZImagePipeline` | MLX int8 → Q8_A (text encoder, transformer), BF16 stays BF16, VAE f32 | placed across devices, below |

Common to both:

* Size: 64..2048 pixels each way, rounded to the nearest multiple of 16 (latent
  patches are 16×16 pixels); steps clamped to 1..100.
* Defaults: 1024×1024, random seed, and the model's step count: 4 for FLUX.2
  [klein], 9 for Z-Image-Turbo (`run`, and the API's `width`, `height`,
  `steps`, `seed`, top-level or in `options`; a missing or `0` `steps` means
  the model's default). The UI defaults to 512×512 and leaves steps to the
  model unless you type a number.
* Prompts longer than 512 tokens are cut to 512. There is no negative prompt
  or classifier-free guidance: both models are distilled to work without it.
* The VAE decodes images larger than 64×64 latents (512×512 pixels) in
  overlapping 64-latent tiles (16 latents overlap, blended), so memory stays flat.
* Weights that don't fit in a device's VRAM go to host memory the GPU reads
  over the bus (`MemoryKind::Host`): free on an integrated GPU, slow on a
  discrete one. `VKLLM_VERBOSE=1` prints the load time and, for Z-Image, the
  placement and each device's weights in VRAM and in host memory; the load line
  of `run` and `serve` shows the placement too.
* Matmuls use the float kernels. `VKLLM_INT8_IMAGES=1` opts the transformer
  (and text encoder) into the 8-bit kernels where the 8-bit path is on for the
  device (see `VKLLM_INT8`); Q4_1 and Q8_A both have 8-bit decoders. On
  emulated devices that is much slower (submissions are cut 16× smaller to
  compensate). A seeded comparison against the float path (FLUX.2, 8 image
  pairs) found no visible regression (mean SSIM 0.92).
* `VKLLM_IMAGE_SYNC=1` times every stage and names the one that fails.

### Q8_A weights

`Q8_A` is vkllm's own 8-bit affine format (not a ggml type, never in GGUF
files): blocks of 32 weights with an f16 scale `d` and minimum `m` and 32
signed bytes, value `q·d + m`, 36 bytes per block, uploaded unchanged (9 words).
MLX's 8-bit affine weights (`q` 0..255 in groups of 32 or a multiple, f32 or
bf16 `scale` and `bias`) convert exactly up to rounding the scale and minimum
to f16: `d = scale`, `m = bias + 128·scale`, `q − 128` in the byte. The bit
width comes from `model_index.json`'s `quantization` (`FP4`/`INT4`/`Q4` → 4,
`FP8`/`INT8`/`Q8` → 8), since the packed width can't tell 4-bit groups of 64
from 8-bit groups of 32. Conversion runs on up to 8 threads.

### Z-Image

The pipeline follows diffusers' `ZImagePipeline`:

1. **Prompt**: `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`
   (Qwen3's template with thinking enabled), tokenized and run through the
   first 35 of the encoder's 36 layers; the result is its second to last
   hidden state for the prompt's tokens (no padding).
2. **Timestep work, on the CPU**: sigmas `linspace(1, 1/steps)` shifted by
   `scheduler/scheduler_config.json` (`shift` 3, static: `3s / (1 + 2s)`; with
   `use_dynamic_shifting` the exponential shift with `mu` from the image's
   token count), the timestep embedding of `(1 − sigma)·1000` (sinusoids, MLP),
   and for every step and modulated block its four RMS norm weights with the
   adaLN modulation folded in (`norm1·(1 + scale)`, `norm2·tanh(gate)`). This
   is a few hundred thousand weight rows per image, done once before the
   first step on one thread per block.
3. **Caption** (once per image): RMS norm and linear embedding, padded to a
   multiple of 32 tokens with the learned caption pad token, then the two
   caption refiner blocks (no modulation).
4. **Each step**: the latent patches (2×2 latent pixels, 64 values) embedded,
   padded to a multiple of 32 with the image pad token, two noise refiner
   blocks over the image tokens, then the 30 main blocks over
   `[image | caption]`, then the final layer (LayerNorm × (1 + scale),
   projection) on the image tokens. The Euler step
   `latents += (sigma − sigma_next) · output` runs on the CPU.
5. **VAE**: latents `/ 0.3611 + 0.1159` (the VAE config's scaling and shift),
   FLUX.1's 16-channel decoder.

Every block is `x += RMSNorm(attention(RMSNorm(x)·w1))·w2`, then the same
with the SwiGLU feed-forward (width 10240), RMS norms eps 1e-5. Attention has
30 heads of 128, RMS-normed queries and keys, and RoPE over three axes (32,
48 and 48 dimensions, theta 256): caption token `i` at `(1 + i, 0, 0)`, image
token at `(caption tokens + 1, row, column)`, image padding at `(0, 0, 0)`.
The feed-forward runs in chunks of 1024 tokens to bound its scratch.

**Placement** (`ZImage::plan`): the parts go onto the devices in order, text
encoder first, then the embedders and refiners with layer 0, then layers 1..29,
the final layer and the VAE, filling each device up to 85% of its free VRAM;
each device that gets transformer layers also reserves their activations for
a 1024×1024 image (about 0.5 GB). Whatever doesn't fit stays on the last
device, in host memory. Each device runs its layers in turn: once per step
and device boundary the hidden state (`tokens × 3840` floats, 71 MB at
1024×1024) goes through host memory to the next device. Only the devices the
plan uses are opened. With `--gpu`/the server's devices, the spec's order is
the fill order; with none, every GPU, the one with the most free VRAM first.
The fp8 model needs about 4 GB for the encoder, 7 GB for the transformer and
0.6 GB for the VAE and its scratch, so on 8 GB GPUs it takes two of them.

## Benchmarking and profiling

* `vkllm bench <model> -p 512 -n 128 -r 5`: see [bench](#vkllm-bench-model).
  Use `-p 6000` to include long-context decoding (bench sizes its own
  context, so there is no `--ctx`).
* `python3 tools/bench_vs_ollama.py`: vkllm against a running Ollama on the
  same machine. It sends both the same `/api/generate` requests (a
  ~550-token prompt, `num_ctx` 8192, 256 generated tokens, a fixed seed;
  `--ctx`, `--predict`, `--runs` change them) and reads each server's own
  `prompt_eval_*`/`eval_*` timings; image models (Ollama capability `image`)
  are timed at 1024×1024. vkllm runs as `vkllm serve` on `--port` (11435),
  started and stopped per model so only one engine holds GPU memory at a
  time; `--vk-gpu` passes it `--gpu`. Every Ollama model except embedding
  models is benchmarked unless `--models` lists some; `--greedy` adds a
  temperature-0 run. Results go to `<--out>/results.jsonl`, one line per
  model and engine. Models already there are skipped, a job that was running
  when the machine went down is recorded as failed (so a restart doesn't run
  straight into the same crash), and `--engines vkllm --retry-failed` re-runs
  vkllm's failures, e.g. after adding an architecture. `--table <results.jsonl>`
  prints the Markdown table. To compare both engines on one card, start a
  second Ollama on another port limited to it
  (`OLLAMA_HOST=127.0.0.1:11436`, `CUDA_VISIBLE_DEVICES=<GPU UUID>`,
  `OLLAMA_VULKAN=0` so its Vulkan backend doesn't pick up the other cards)
  and pass `--ollama http://127.0.0.1:11436 --vk-gpu <UUID prefix>`. The
  2026-12-02 results are in the [README](../README.md#vkllm-vs-ollama).
  The other options: `--vkllm <path>` is the binary to serve with (default
  `target/release/vkllm`, `.exe` on Windows), `--ollama <url>` Ollama's
  address (default `http://127.0.0.1:11434`), `--cooldown <s>` the pause
  between jobs (default 20 s), and `--lock <file>` a file whose modification
  time is refreshed while the run goes on (for example a GPU test lock, so it
  doesn't look stale during a long run). Besides `results.jsonl`, `--out`
  gets `progress.txt` (the log printed to the console),
  `vkserve-<model>-<variant>.log` (each `vkllm serve`'s output),
  `running.json` (the job in progress, which is how an interrupted job is
  found) and, for image models, the first image each engine made
  (`<engine>-<model>.png`).
* `vkllm run <model> "<prompt>" -v --profile`: after the reply, GPU time per
  generated token (averaged over the reply's tokens) per kernel (top 12, with
  dispatches per token and share), per device with its three slowest kernels,
  and host time per token: recording, submit + wait, and the rest. Profiling
  puts a barrier between all dispatches, so it is slightly slower.
  `VKLLM_PROFILE_SHAPES=1` splits matrix products by shape. Needs GPU
  timestamps.
* Kernel bandwidth probes (ignored tests, run explicitly):

  ```bash
  cargo test --release -p engine --test bandwidth -- --ignored --nocapture           # all
  cargo test --release -p engine --test bandwidth decode -- --ignored --nocapture    # matrix-vector per format and row count
  cargo test --release -p engine --test bandwidth prefill -- --ignored --nocapture   # prompt matmuls
  cargo test --release -p engine --test matmul_speed -- --ignored --nocapture        # float vs 8-bit prompt matmul per format
  ```

  `matmul_speed` times `mul_mat` against `quantize_q8` + `mul_mat_q8` on a
  4096 × 4096 × 512-token product per 8-bit format and prints the ratio, as
  the load-time timing does; `VKLLM_MM_SHAPE=q4_k,<rows>,<k>,<tokens>` picks
  one shape.

  `VKLLM_TEST_DEVICE=<index>` picks the GPU. A format well below the others
  is limited by its decode arithmetic or input reads, not by memory.
* Power and heat with several GPUs: pipelined prompts keep every card busy at
  once, so a rig draws close to the sum of its cards' power limits, with
  spikes above them. On a four-card machine (three GTX 1070 at 151 W, one GTX
  1660 SUPER at 125 W), one-second `nvidia-smi` samples show single 1070s at
  up to 194 W and up to 595 W for the four cards together; with too small a
  power supply a card can drop off the bus, and power caps (`nvidia-smi -pl`)
  are the stopgap. A card that reaches its 83 °C target is held at base clock
  (1518 MHz on a GTX 1070 instead of about 1820) and becomes the slowest stage
  of the pipeline: 13–23% less prompt speed than an identical cooler card in
  all-cards stress runs. Uncapped, on that machine: gemma4:31b pp512 98.7 tok/s,
  tg128 8.1 (capped: 96.7 and 7.7); pp30000 64.5 and 6.3 tok/s at 30K;
  gemma4:26b pp512 267 tok/s, tg128 37.6; pp32000 184 and 28.4 tok/s at 32K.

## Tests

See the README's Testing section; the environment variables the tests read
are listed [above](#environment-variables). Note that `cargo test` does not
rebuild the `vkllm` binary.

## Licensing and release notices

vkllm is Copyright (C) 2026 Pasquale Nicola Popolizio. Its license is
`AGPL-3.0-or-later`, set by the `license` field of the workspace `Cargo.toml`,
which every crate inherits. The license text is `LICENSE` in the repository
root.

The AGPL asks a modified version that people use over a network to offer them
its source. vkllm does that through `repository` in the workspace
`Cargo.toml`, read at build time (`CARGO_PKG_REPOSITORY`): `GET /api/version`
returns it as `source` together with `license`, and the desktop UI's **Source
code (AGPL-3.0)** button opens it. Anyone running a modified vkllm for others
should point `repository` at their modified source.

Three things keep the project's licensing in order:

* `THIRD_PARTY_NOTICES.md` (kept by hand): code ported from or written
  following other projects (llama.cpp / ggml and Ollama, MIT; Hugging Face
  Transformers and Diffusers, Apache-2.0), test data from them (llama.cpp's
  Gemma 4 tokenizer vectors, Google's Gemma 4 chat template), and the fonts
  built into `vkllm-ui` (Cantarell, OFL-1.1, embedded on Linux by
  `sctk-adwaita` for Wayland title bars; iced's icon font), each with its
  license text. Add an entry whenever code is ported or copied from another
  project.
* `cargo deny --config release-tools/deny.toml check licenses`: fails if a
  crate built for Linux or Windows (`[graph] targets`) is under a license
  outside `deny.toml`'s allow list, which holds only AGPL-compatible licenses
  (MIT, Apache-2.0, BSD, ISC, Zlib, BSL-1.0, Unicode-3.0, CDLA-Permissive-2.0
  and similar). Run it after adding or updating a dependency.
* `cargo about generate -c release-tools/about.toml --workspace --locked --fail
  -o THIRD-PARTY-LICENSES.md release-tools/about.hbs`: writes the license text
  of every crate in the Linux and Windows builds (build- and test-only
  dependencies left out, vkllm's own crates skipped by the template). A
  dual-licensed crate is listed under the first license of `about.toml`'s
  `accepted` list that it offers. The file is generated, not kept in the
  repository; ship it with each binary release next to `LICENSE` and
  `THIRD_PARTY_NOTICES.md`.

Both tools install with `cargo install --locked cargo-deny` and
`cargo install --locked cargo-about --features cli`
([release-tools/README.md](../release-tools/README.md)).
