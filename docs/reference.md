# vkllm reference

Everything the `vkllm` binary, the server and the engine can be told, and
how the mechanics behind the options work. The [README](../README.md) is the
overview; this page is the complete list. Facts here are taken from the source
(the file is named where it helps).

* [Commands and flags](#commands-and-flags)
* [Environment variables](#environment-variables)
* [Config file](#config-file)
* [Where settings come from](#where-settings-come-from)
* [Logs and crash reports](#logs-and-crash-reports)
* [Read-only model folders](#read-only-model-folders)
* [Models from Hugging Face](#models-from-hugging-face)
* [GPU selection (`--gpu` / `-g`)](#gpu-selection---gpu---g)
* [Layer splitting across GPUs](#layer-splitting-across-gpus)
  * [Automatic placement](#automatic-placement)
  * [Legacy placement](#legacy-placement)
* [Memory: weights, KV cache and scratch buffers](#memory-weights-kv-cache-and-scratch-buffers)
  * [Allocation blocks](#allocation-blocks)
    * [Finding a load crash](#finding-a-load-crash)
* [Experts streamed from disk](#experts-streamed-from-disk)
* [Several models at once](#several-models-at-once)
* [Context length, truncation and context shift](#context-length-truncation-and-context-shift)
* [Ring KV caches (Gemma 3 and 4, Inkling 2)](#ring-kv-caches-gemma-3-and-4-inkling-2)
* [Recurrent state (Nemotron-H, Qwen 3.5, 3.6 and 4)](#recurrent-state-nemotron-h-qwen-35-36-and-4)
* [KV-cache prefix reuse and snapshots](#kv-cache-prefix-reuse-and-snapshots)
* [Kernel selection](#kernel-selection)
  * [Matrix-vector kernels and rows per subgroup](#matrix-vector-kernels-and-rows-per-subgroup)
  * [Prompt matmuls: large, small and 8-bit](#prompt-matmuls-large-small-and-8-bit)
  * [Attention: flash prefill and flash decode](#attention-flash-prefill-and-flash-decode)
  * [Gemma 3](#gemma-3)
  * [Nemotron-H (Mamba2 hybrid)](#nemotron-h-mamba2-hybrid)
  * [Qwen 3.5 and 3.6 (Gated DeltaNet hybrid)](#qwen-35-and-36-gated-deltanet-hybrid)
  * [Qwen 4 (hyper-connections, Gated DeltaNet, QSA, Engram)](#qwen-4-hyper-connections-gated-deltanet-qsa-engram)
  * [MiniCPM5](#minicpm5)
  * [Inkling 2 Mini](#inkling-2-mini)
  * [Amazon Ergo](#amazon-ergo)
  * [Llama 3.2 Vision](#llama-32-vision)
  * [Images through a vision projector](#images-through-a-vision-projector)
  * [Weight layouts (Q4_K, Q6_K, IQ4_NL, IQ2_XXS, NVFP4)](#weight-layouts-q4_k-q6_k-iq4_nl-iq2_xxs-nvfp4)
  * [Gemma 4 mixture of experts (26B-A4B)](#gemma-4-mixture-of-experts-26b-a4b)
  * [Speculative decoding with Gemma 4's draft model](#speculative-decoding-with-gemma-4s-draft-model)
  * [Speculative decoding with Inkling 2's draft model](#speculative-decoding-with-inkling-2s-draft-model)
  * [Speculative decoding with Ergo's draft model](#speculative-decoding-with-ergos-draft-model)
  * [Draft length](#draft-length)
  * [Multi-token prediction (Nemotron 3.5)](#multi-token-prediction-nemotron-35)
  * [Multi-token prediction (Qwen 3.5 and 3.6)](#multi-token-prediction-qwen-35-and-36)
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
| `--help`, `-h` / `--version`, `-V` | Help / version, with the commit vkllm was built from when it was built in a clone of the repository. |

### `vkllm devices [-v] [--measure]`

Lists every Vulkan device: index, name, type, vendor, free / total VRAM,
driver, and `[unusable: why]` for devices that can't run vkllm (needs Vulkan
1.1, a compute queue, subgroup arithmetic in compute shaders and large enough
compute limits). Under each usable GPU it shows the speed profile [automatic
placement](#automatic-placement) uses, if one was measured: read rates in GB/s
of a one-token matrix-vector product per weight type, prompt multiply-adds per
second per weight type at 512 tokens (matrices of 4,096 rows), the prompt
attention rate, the GPU time a kernel launch adds, a submission's round trip,
and copies to and from host memory. Without a profile it says `speeds: not
measured yet`.

| flag | meaning |
|---|---|
| `-v`, `--verbose` | Also the UUID, Vulkan version, subgroup size, max workgroup size, shared memory, max storage-buffer range, max allocation, int8 dot product support (`accelerated`, `supported, not accelerated` or `not supported`), every memory heap (size, budget, used, device-local) and every memory type; and every measured weight type, with prompt rates at every token count (16 to 512) for dense and expert products. |
| `--measure` | Measure every usable GPU's profile again (a few seconds each) and save it, replacing the cached one. A device without GPU timestamps can't be measured and says why. |

### `vkllm run <MODEL> [PROMPT]`

Chats with a model (no prompt: interactive) or completes one prompt. `MODEL`
is a model name (`qwen2.5:0.5b`, `user/model:tag`, `hf.co/org/repo:Q4_K_M`),
a link to a model [on Hugging Face](#models-from-hugging-face), or a path to a
`.gguf` file (of a split model, the first). A name that isn't downloaded yet is
pulled first.

| flag | default | meaning |
|---|---|---|
| `-g`, `--gpu <SPEC>` | `auto` | Devices to use, see [GPU selection](#gpu-selection---gpu---g). `auto` uses the devices (and split) saved in the config file, if any, else every usable GPU. |
| `--split <A,B,…>` | by `--placement` | Relative share of layers per device, in `--gpu` order. See [Layer splitting](#layer-splitting-across-gpus). |
| `--placement <RULE>` | `$VKLLM_PLACEMENT`, config, `auto` | How layers go onto two or more devices without `--split`: `auto`, `fewest` or `legacy`, see [Automatic placement](#automatic-placement). |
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
| `-i`, `--image <FILE>` (alias `--audio`) | none | [Llama 3.2 Vision](#llama-32-vision) and the models with a [vision projector](#images-through-a-vision-projector) (Qwen 3.5, 3.6 and 4, Gemma 3 and 4, LLaVA): a PNG, JPEG or WebP to ask about; for Gemma 4 E2B and E4B also a WAV, MP3 or FLAC file ([audio](#gemma-4-audio)). It goes with the first message, and again with the first after `/clear`. Other models refuse it. |
| `--draft <FILE>` | the store's | Draft model for [speculative decoding](#speculative-decoding-with-ergos-draft-model) when `MODEL` is a `.gguf` file (models of the store bring their own). |
| `--stream-experts <MODE>`, `--stream-ram <SIZE>`, `--stream-vram <SIZE>`, `--stream-core <TYPE>`, `--stream-mirror <FILE>` | see there | Mixture-of-experts models larger than VRAM: read experts from disk as they are needed, see [Experts streamed from disk](#experts-streamed-from-disk). |

Other sampling options (top-k, top-p, penalties, stop strings, …) come from
the model's Ollama `params` layer; `run` has no flags for them (the server
takes them as `options`).

Interactive commands: `/bye`, `/exit` or `/quit` ends the chat, `/clear`
forgets the history (keeping the system prompt), and a line starting with
`"""` begins a multi-line message that ends at a line ending in `"""`.
Reasoning is printed dimmed on a terminal, under `Thinking...`; tool calls
are printed as `[tool call] name(arguments)`.

With [automatic placement](#automatic-placement) on two or more devices, the
load prints `placement auto: devices 1 > 2, predicted 2000-token prompt N
tok/s, generation N tok/s`: the devices in pipeline order (the output device
last) and the speeds predicted for the reference request; `(N better-ranked
arrangements didn't fit when loaded)` follows when the first ones failed to
allocate. With `$VKLLM_VERBOSE` set, every candidate is listed first, as by
[`vkllm place`](#vkllm-place-model).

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
| `--split <A,B,…>` | by `--placement` | As for `run`. |
| `--placement <RULE>` | `$VKLLM_PLACEMENT`, config, `auto` | As for `run`. |
| `-p`, `--prompt <N>` | `512` | Prompt tokens per pass (must be at least 1). |
| `-n`, `--gen <N>` | `128` | Generated tokens per pass. |
| `-r`, `--reps <N>` | `5` | Measured passes (must be at least 1). |
| `--batch <N>` | `512` | Prompt batch size, as for `run`. |
| `--draft <FILE>`, `--stream-…` | | As for `run`. |

How it measures: the prompt is pseudo-random (xorshift, fixed seed) non-control
tokens from the first 32,000 ids, so runs are repeatable. Each pass clears the
cache, processes the prompt, then generates greedily with the argmax taken on
the GPU (as in normal generation, no penalties). Generation therefore runs at a
context of `-p` tokens: `-p 6000` measures long-context decoding too. The
context is `p + n + 16` tokens (at least 256). There is no `--validate` or
`--profile` here; use `run -v --profile` for a breakdown.

`bench` loads the model as `run` does, its draft model and prediction head
included, so it places layers the same way; its generation never drafts (it
measures plain decoding, one token at a time). With automatic placement on
two or more devices it ends with `planner predicted (pp2000/tg200)`: the
speeds the planner predicted for its reference request, which is not
`-p`/`-n` (prompt speed depends on the prompt's length, so compare with `-p
2000`).

Single runs vary a lot on laptops and shared machines (clock scaling, other
work on the memory bus); compare best or median of several reps.

### `vkllm serve`

Serves the Ollama API and the OpenAI-compatible `/v1` routes (see the README
for the endpoint list). Requests for one model run one at a time, in the order
they came; requests for different loaded models run at the same time (see
[Several models at once](#several-models-at-once)).

| flag | default | meaning |
|---|---|---|
| `--host <ADDR>` | `$OLLAMA_HOST`, config, `127.0.0.1:11434` | Address: `host`, `host:port`, `:port`, `[v6]:port`, optional `http://`/`https://` prefix. A host without a port gets 11434; `:port` binds 127.0.0.1. |
| `-g`, `--gpu <SPEC>` | `$VKLLM_DEVICES`, config, every GPU | Devices, see [GPU selection](#gpu-selection---gpu---g). |
| `--split <A,B,…>` | `$VKLLM_SPLIT`, config, by `--placement` | Layer shares. |
| `--placement <RULE>` | `$VKLLM_PLACEMENT`, config, `auto` | How layers go onto two or more devices without a split, as for `run`. Each load prints its placement line in the log. |
| `--ctx <N>` | `$OLLAMA_CONTEXT_LENGTH`, config, `0` | Default context length; `0` = by VRAM. A request's `options.num_ctx` overrides it for that load. |
| `--batch <N>` | `512` | Default prompt batch; `options.num_batch` overrides it. |
| `--keep-alive <DUR>` | `$OLLAMA_KEEP_ALIVE`, config, `5m` | How long an idle model stays loaded. Seconds (`300`), or units `h`, `m`, `s`, `ms` combined (`1h30m`, `2.5s`); `0` unloads right after each request; any negative value keeps it forever. A request's `keep_alive` overrides it. |
| `--max-models <N>` | `$VKLLM_MAX_MODELS`, `$OLLAMA_MAX_LOADED_MODELS`, config, `0` | How many models may be loaded [at once](#several-models-at-once). `0`: as many as fit in VRAM. `1`: a model is unloaded before the next one loads. `2` or more: at most that many, each loaded for its share of the VRAM from the start. |
| `--no-host-memory` | off | Fail a load instead of putting weights, KV cache or scratch buffers in system memory when VRAM is full. |
| `--validate` | off | Khronos validation layer. |
| `--stream-experts <MODE>`, `--stream-ram <SIZE>`, `--stream-vram <SIZE>`, `--stream-core <TYPE>`, `--stream-mirror <FILE>` | see there | For every model the server loads: [Experts streamed from disk](#experts-streamed-from-disk). |

`GET /api/version` answers with Ollama's `version` (`0.12.6`, the Ollama API
level vkllm matches; Ollama clients read only this), `vkllm` (vkllm's own
version), `license` (`AGPL-3.0-or-later`) and `source` (the source code URL,
the workspace `repository` in `Cargo.toml`; see [Licensing and release
notices](#licensing-and-release-notices)).

A request whose `num_ctx` differs from the loaded copy's reloads the model
(`num_ctx` 0 matches whatever the loaded model got); `num_batch` only applies
when a load happens anyway. A model created from another one with the same
weights (`/api/create`) reuses the loaded GPU copy and KV cache. Another model
is loaded beside the loaded ones when it fits in the VRAM they leave, else in
the place of the one that was used least recently; an image model has the
devices to itself. A request that panics unloads its model so the next one
starts clean; the other models stay.

### `vkllm place <MODEL>`

Shows where a model's layers would go on the selected devices, and why,
without loading the model: the table [automatic
placement](#automatic-placement) decides from. A device without a speed
profile is measured first, and the model's layers are timed on a type of
device the first time (one layer at a time is loaded for that; both are
cached). It plans even where a load wouldn't (one device, `--placement
legacy`), to show the numbers, and says so.

| flag | default | meaning |
|---|---|---|
| `-g`, `--gpu <SPEC>` | `auto` | Devices to choose from, as for `run` (including the saved config). |
| `--placement <RULE>` | `$VKLLM_PLACEMENT`, config, `auto` | The rule to pick by. |
| `--ctx <N>` | `0` | Context length; `0` is automatic, as for `run`. |
| `--batch <N>` | `512` | Prompt batch size, as for `run`. |
| `--max-models <N>` | `0` | From 2 up: plan it as the first of this many models that share the devices, as `serve --max-models` does (see [Several models at once](#several-models-at-once)). |

The first line names the rule and the reference request (`$VKLLM_PLACE_REQUEST`)
and whether the draft model was left out because it fits nowhere beside the
model. Then one line per candidate, the pick first (`*`), then the order a load
tries them in: the devices in pipeline order (`1>2`: device 1 holds the first
layers, device 2 the rest and the output), each one's layer range, the
context, the predicted prompt and generation speeds and the whole request's
seconds, and why it lost (`N% slower than the fastest (fewer devices win
within 3%)`, `N% faster than the pick, within the 3% where fewer devices
win`, `N% slower than the pick`, `as fast as the pick (the selection order
decides)`, or `more devices than the pick` under `fewest`; with
`--max-models`, also `a shorter context than the pick` and `N% faster than the
pick, but it slows the other models down more`). Under each, the memory it needs on each device and that device's
free memory. Device sets that can't hold the model follow with `-` and the
reason. A model nothing holds ends with a line saying a load would place it by
free memory, partly in system memory.

```text
$ vkllm place qwen3-coder:30b --gpu all
placement auto: predicted time of a 2000-token prompt and 200 generated tokens
  *  devices 0>1>2     layers 0..5 5..26 26..48  ctx 262144  prompt    897 tok/s  gen   42.2 tok/s     6.97 s  pick
      memory 0: 5.0 GB of 5.7 GB free, 1: 20.0 GB of 24.0 GB free, 2: 21.4 GB of 24.0 GB free
     devices 0>2>1     layers 0..5 5..26 26..48  ctx 262144  prompt    895 tok/s  gen   42.1 tok/s     6.98 s  as fast as the pick (the selection order decides)
     ...
     devices 1>2       layers 0..24 24..48       ctx 251904  prompt    833 tok/s  gen   41.5 tok/s     7.22 s  4% slower than the fastest (fewer devices win within 3%)
     ...
     devices 1         layers 0..48              ctx  24576  prompt    664 tok/s  gen   41.6 tok/s     7.82 s  12% slower than the fastest (fewer devices win within 3%)
     ...
  -  devices 0         doesn't hold the model even with a 4096-token context
```

### `vkllm pull [--list] <MODEL>`

Downloads from `registry.ollama.ai`, or from Hugging Face for `hf.co/...` names
and links (see [Models from Hugging Face](#models-from-hugging-face)), into the
first model directory. Resumes partial downloads and verifies every blob's
sha256. Blobs already in any model directory (including read-only ones) are not
downloaded again. If the first directory is
[read-only](#read-only-model-folders), or its drive has less room than what is
left to download, it fails at once with a message saying so. A connection that
stays silent for a minute counts as lost, and is tried again.

| flag | meaning |
|---|---|
| `--list` | Download nothing: list the models in a Hugging Face repository, smallest first, with their size (without a vision projector), the number of files, and the name to pull each by. `*` marks quantizations whose name says that they are in a [format](../README.md#models-and-formats) vkllm doesn't run yet. |

### `vkllm link <NAME> <FILE.gguf>`

Gives a GGUF file kept anywhere a name in the model store, so that the server
and `vkllm-ui` can use it too, without copying it: the store gets a link to the
file (a symbolic one; on Windows, where making those needs a privilege, else a
hard link, which works on the same drive only) and a manifest. `vkllm rm`
removes the link and leaves the file alone. If the file moves, link it again
under the same name. Before it reads the file, it checks that vkllm can run the
model: its architecture and the formats of its weights.

For a model split into several files, name the first (`…-00001-of-00003.gguf`),
with the others in the same folder. The manifest then has a layer for each, as
for a [split model from Hugging Face](#models-from-hugging-face).

The **Add GGUF file…** button of [`vkllm-ui`](#vkllm-ui)'s Models tab does the
same.

| flag | meaning |
|---|---|
| `--draft <FILE>` | A draft model for [speculative decoding](#speculative-decoding-with-ergos-draft-model) that goes with it. |
| `--projector <FILE>` | A [vision projector](#images-through-a-vision-projector) that goes with it. |
| `--digest <SHA256>` | The model file's SHA-256, if you know it. The store names files by it, so without this flag the whole file is read once, which also shows how far it is. It is not checked. Not for split models. |

```bash
vkllm link ergo /mnt/ergo/Ergo-IQ2_XXS-Q2_K.gguf
```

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

### `vkllm logs`

The folder with the [logs](#logs-and-crash-reports), and every log in it, newest
first, with its size, when it was last written to and how the run ended:

| shown | meaning |
|---|---|
| `ended normally` | The command finished, or was stopped with Ctrl+C, by a signal, by closing its terminal or by the desktop app. |
| `stopped with an error` | It ended with the error in the log's last line. |
| `crashed` | A crash is in the log. A server can have gone on after a crash inside one request. |
| `still running` | Its process still runs. |
| `cut off (killed, or the computer went down)` | The log just stops: the process was killed (also by Linux when memory ran out), or the computer went down. |

The last line is the address to report problems at.

### `vkllm-ui`

The desktop window (see README). It saves `devices`, `split`, `placement`,
`host`, `num_ctx`, `keep_alive` and `max_models` (the Server tab's **Models at
once**, empty for automatic) into the config file, and runs `vkllm
serve` (the binary next to it) as a child process, with `--placement` set to
the Devices tab's choice.

The sidebar on the left holds the tabs and, at the bottom, `Server running`
with the version and address of whatever server answers at the Server tab's
address, or `Server stopped`. The status bar shows what happened last. Failures
show in a banner above the page, until **Dismiss** or the next thing that
works. If the server stops by itself, the banner says how, and where its
[log](#logs-and-crash-reports) is.

**Open log folder** on the Server tab opens the folder with the logs in the
file manager (`explorer` on Windows, `xdg-open` on Linux, `open` on macOS); it
is created if there is none yet. The window and the server it starts each write
a log of their own.

The window follows one design system, all of it in `crates/ui/src/style.rs`: a
six-color palette, the text sizes, the pane widths and the button and panel
styles. The other colors are the lighter and darker
steps iced derives from the palette (a test compares them with the design
system's values), so change a color in the palette, not in a view. Text is set
in iced's default fonts, Open Sans and Noto Sans Mono, where they are
installed, else in the fonts the system has; neither is built in.

The Devices tab lists every device with its free and total VRAM and its
speed: the read rate of 4-bit (Q4_K) weights for one token and the
multiply-adds per second on them for a 512-token prompt (`199 GB/s · 3.6
T/s`), from the cached [speed profile](#automatic-placement), or `–` without
one. **Placement** chooses `auto`, `fewest` or `legacy` for loads without
split shares. **Measure speed** measures the selected devices' profiles again
and saves them (as `vkllm devices --measure` does); a device that can't be
measured shows `n/a` and the reason goes to the log.

The **Model folders** section at the top of the Models tab shows and edits the
config file's `models` list, the same setting as `vkllm config models`:

* Each folder in effect is listed with its model count and role: `Downloads
  go here` (the first), `Read-only here: no downloads` (a first folder vkllm
  can't write, see [Read-only model folders](#read-only-model-folders)), `Read
  from`, `Read from (read-only drive)`, `Ollama's store, always read`, or `Not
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
  `Read-only` instead of a Delete button.

**Get a model**, at the bottom of the Models tab, has two ways to add one:

* **Pull** (or Enter) downloads the model named in the field, as `vkllm pull`
  does: a name from Ollama's library, `hf.co/<owner>/<repository>`, or a link to
  Hugging Face. For a Hugging Face repository, **Show quantizations** asks which
  there are and turns into a list of them with their sizes; choosing one puts it
  into the name. Those vkllm doesn't run yet say so. See [Models from Hugging
  Face](#models-from-hugging-face).
* **Add GGUF file…** opens a form for a model that is already on the computer,
  which does what [`vkllm link`](#vkllm-link-name-filegguf) does. **Browse…**
  opens the system's file dialog (as for the folders above; the path can be
  typed too). The name is suggested from the file's name, until you type your
  own; a name that is taken gets a warning, because adding the file replaces
  that model. A vision projector and a draft model can be added with it. The
  files stay where they are. If the first model folder is read-only, or the
  server in use runs on another computer, which won't see the file, the form
  says so.

One pull or addition runs at a time, with its progress and a **Cancel** button
under the field. A canceled download goes on where it stopped when the model is
pulled again; a canceled addition brings the form back. Both are done by the
window itself, not by the server, and go to this computer's first model folder.

**Source code (AGPL-3.0)**, at the right end of the status bar, opens the
source code URL (the workspace `repository`) in the default browser
(`xdg-open` on Linux, `explorer` on Windows, `open` on macOS) and shows the
license and URL in the status bar; if no browser can be started, a banner
shows the URL.

## Environment variables

User-facing:

| variable | read by | values | effect |
|---|---|---|---|
| `VKLLM_MODELS` | all commands, UI | path list (`;` on Windows, `:` elsewhere) | Model directories, as `--models`. Wins over the saved list, which `vkllm-ui` then shows but can't edit. |
| `VKLLM_CONFIG` | all commands, UI | file path | Config file location. |
| `VKLLM_LOGS` | all commands, UI | directory, or `0` | Folder for the [logs](#logs-and-crash-reports) (default `%LOCALAPPDATA%\vkllm\logs` on Windows, else `$XDG_STATE_HOME/vkllm/logs`, `~/.local/state/vkllm/logs`). `0` turns them off. |
| `VKLLM_CACHE` | all GPU work | directory | Cache directory (default `$XDG_CACHE_HOME/vkllm`, `~/.cache/vkllm`, `%LOCALAPPDATA%\vkllm\cache`): pipeline caches, the device speed profiles (`devices.json`) and the layer timings (`layers.json`) of [automatic placement](#automatic-placement). Deleting a file there only makes vkllm measure again. |
| `VKLLM_PLACEMENT` | `run`, `bench`, `serve`, `place` | `auto`, `fewest`, `legacy` | Default `--placement` (case-insensitive; any other value is an error). |
| `VKLLM_PLACE_REQUEST` | `run`, `bench`, `serve`, `place` | `prompt,generated`, e.g. `2000,200` | The reference request [automatic placement](#automatic-placement) predicts (default 2,000 prompt tokens and 200 generated); the prompt must be at least 1. Anything else is an error. |
| `VKLLM_LAYER_TIMING` | `run`, `bench`, `serve`, `place` | `0` | Don't time the model's layers for automatic placement; predict from the device profiles alone (less accurate, mostly for mixture-of-experts models). |
| `VKLLM_BLOCK_MB` | all GPU work | MiB, positive integer | Largest memory block buffers are packed into (default 64, never above the device's `maxMemoryAllocationSize`); `1024` restores the old size. Any other value fails every allocation with an error naming the variable. See [Allocation blocks](#allocation-blocks). |
| `VKLLM_DEVICES` | `serve` | device spec | Default `--gpu`. |
| `VKLLM_SPLIT` | `serve` | `3,1` | Default `--split`; an unparsable value is an error. |
| `OLLAMA_HOST` | `serve` | address | Default `--host`. |
| `OLLAMA_CONTEXT_LENGTH` | `serve` | integer | Default `--ctx` (ignored if not a number). |
| `OLLAMA_KEEP_ALIVE` | `serve` | duration | Default `--keep-alive`. |
| `VKLLM_MAX_MODELS` | `serve` | integer | Default `--max-models`; anything but a number is an error. |
| `OLLAMA_MAX_LOADED_MODELS` | `serve` | integer | Default `--max-models` without `$VKLLM_MAX_MODELS` (ignored if not a number). |
| `OLLAMA_ORIGINS` | `serve` | comma list | Extra allowed CORS origins; `*` allows all, a trailing `*` is a prefix match. Localhost, `127.0.0.1`, `0.0.0.0`, `[::1]` and `app://`, `file://`, `tauri://`, `vscode-webview://`, `vscode-file://` origins are always allowed; a request carrying any other `Origin` header gets 403. |
| `OLLAMA_MODELS` | all commands | directory | An Ollama store searched read-only (as are `~/.ollama/models` and `/usr/share/ollama/.ollama/models`). |
| `HF_TOKEN` | `pull`, `run`, `serve`, UI | access token | Hugging Face access token for gated and private repositories. This and the next three are the variables of Hugging Face's own tools; see [Models from Hugging Face](#models-from-hugging-face). |
| `HF_TOKEN_PATH`, `HF_HOME`, `XDG_CACHE_HOME` | `pull`, `run`, `serve`, UI | file, directory, directory | Without `$HF_TOKEN`: where the token file of `hf auth login` is: `$HF_TOKEN_PATH`, else `$HF_HOME/token`, else `$XDG_CACHE_HOME/huggingface/token`, else `~/.cache/huggingface/token`. |
| `VKLLM_STREAM_EXPERTS` | `run`, `bench`, `serve` | `auto`, `on`, `off` | Default `--stream-experts`. This and the next four are described under [Experts streamed from disk](#experts-streamed-from-disk); a value that can't be read is an error. |
| `VKLLM_STREAM_RAM`, `VKLLM_STREAM_VRAM` | `run`, `bench`, `serve` | size, e.g. `16G` | Default `--stream-ram` and `--stream-vram`. |
| `VKLLM_STREAM_CORE` | `run`, `bench`, `serve` | `auto`, `q8`, `file` | Default `--stream-core`. |
| `VKLLM_STREAM_MIRRORS` | `run`, `bench`, `serve` | path list (`;` on Windows, `:` elsewhere) | Default `--stream-mirror`. |
| `VKLLM_VISION` | `run`, `serve` | `0` | Don't load the [vision projector](#images-through-a-vision-projector) beside a model (Qwen 3.5, 3.6 and 4, Gemma 3 and 4, LLaVA, Inkling 2; saves its VRAM; requests with images or audio are then refused and `/api/show` drops `vision` and `audio`). Any other value or unset: load it when the model has one. |
| `VKLLM_CROSS_IMAGES` | `run`, `serve` | positive integer, default `2` | [Llama 3.2 Vision](#llama-32-vision): room in the cross-attention caches for this many images in a row (image tokens next to each other, seen together), counted as full-size 4-tile images (a 1-tile image takes a quarter). Each costs about 210 MB of VRAM (11b); a group that doesn't fit is an error. |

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
| `VKLLM_DRAFT` | integer | [Speculative decoding](#speculative-decoding-with-gemma-4s-draft-model) with a draft model ([Gemma 4's](#speculative-decoding-with-gemma-4s-draft-model), [Inkling 2's](#speculative-decoding-with-inkling-2s-draft-model), [Ergo's](#speculative-decoding-with-ergos-draft-model)) or a multi-token prediction head ([Nemotron 3.5](#multi-token-prediction-nemotron-35), [Qwen 3.5 and 3.6](#multi-token-prediction-qwen-35-and-36)): a fixed number of tokens drafted per round (at most 8 with Gemma 4's draft model, 7 with Inkling 2's, 8 with Ergo's, 4 with a head). Wins over the request's `draft_num_predict` option, which is instead the most a round drafts (the [draft length](#draft-length) tuner picks each round's count). Unset and without the option: up to 3 at temperature ≤ 0.5, off above, but with Ergo's draft model up to 8 at any temperature. `0` loads neither the draft model nor a head. Qwen 3.5/3.6's head is loaded unless this is `0`; Nemotron 3.5's only when it is 1 or more. |

Diagnostics:

| variable | effect |
|---|---|
| `VKLLM_DEBUG_PROMPT` | `run`: print every rendered prompt. |
| `VKLLM_LOG_REQUESTS` | `serve`: print each request's method, path and first 4,000 characters of its body. |
| `VKLLM_CPU_SAMPLING` | Any value but `0`: read back every logit and sample on the CPU (normally only the top-k candidates cross to the host). |
| `VKLLM_PROFILE_SHAPES` | With `--profile`: name matrix products by `m×k×n` as well as kernel. |
| `VKLLM_DRAFT_TIMING` | `run` and `serve` with a draft model or prediction head: print the time spent drafting and verifying, and the [draft length](#draft-length) tuner's step times and acceptance counts. `2` also prints each step of a draft model that tells its confidence (Ergo's): the drafts verified and accepted, the time, and the confidence in each. |
| `VKLLM_PROFILE_PROMPT` | With `--profile`: also count prompt batches, which `--profile` otherwise skips. The "per generated token" averages then cover every batch (plain path only, not pipelined prompts). |
| `VKLLM_IMAGE_SYNC` | Image models: wait for each piece of GPU work, print per-stage submissions, total and slowest time, and name the stage that fails. Slower. |
| `VKLLM_VERBOSE` | Print [automatic placement](#automatic-placement)'s table of candidates at each load (as `vkllm place` shows it); total load time (LLM and image models); for Z-Image also the placement and each device's weights in VRAM and host memory; for models with a vision projector each image's token grid and encoder time (and each sound file's tokens and encoder time); for Llama 3.2 Vision each image's tokens and encoder time. |
| `VKLLM_LOAD_TRACE=<file>` | LLM loading: append each allocation, tensor upload and copy to `<file>`, flushed to disk line by line so the last step before a system crash survives. Slower loads. See [Finding a load crash](#finding-a-load-crash). |

Build, UI and tests:

| variable | effect |
|---|---|
| `VKLLM_DUMP_WGSL` | Build time: also write each preprocessed shader as `.wgsl` next to its `.spv` in Cargo's `OUT_DIR`. |
| `VKLLM_UI_SCREENSHOTS=<dir>` | `vkllm-ui` screenshot mode: visit every tab, save screenshots to `<dir>`, exit. |
| `VKLLM_UI_START` | In screenshot mode: start the server on the Server tab and wait for it. |
| `VKLLM_UI_PROMPT`, `VKLLM_UI_MODEL` | In screenshot mode: send this prompt (to this model) on the Chat tab and wait for the reply. |
| `VKLLM_TEST_DEVICE=<index>` | Kernel, image-kernel, Qwen 4 (and 3.5) kernel (`qwen4_kernels`), Inkling 2 kernel (`inkling_kernels`), image- and audio-encoder (`vision`, `mllama`, `audio`) and bandwidth tests: run on this device. |
| `VKLLM_VALIDATION` | Kernel tests: enable the validation layer. |
| `VKLLM_Q8_SHAPE=ty,m,k,n` | `matmul_q8_formats` test: one shape only (e.g. `q4_k,2048,1024,64`). |
| `VKLLM_TEST_MODELS=a.gguf,b.gguf` | `moe` test: GGUFs to check against the CPU reference. |
| `VKLLM_TEST_TOKENS=<n>` | `moe`, `gemma4`, `gemma3` and `nemotron_h` tests: prompt length (default 150, 120, 120 and 100). |
| `VKLLM_TEST_GEMMA4=<file.gguf>` | `gemma4` and `tokenizer` tests: a (truncated) Gemma 4 GGUF to check against the CPU reference and llama.cpp's tokenizer vectors. |
| `VKLLM_TEST_GEMMA3=<file.gguf>` | `gemma3` and `tokenizer` tests: a (truncated) Gemma 3 GGUF (gemma3:270m's blob works whole) to check against the CPU reference, and its vocabulary against llama.cpp's Gemma 4 tokenizer vectors. |
| `VKLLM_TEST_MLLAMA=<file.gguf>` | `mllama` test: a (cut-down) Llama 3.2 Vision GGUF whose image encoder and text model (with one image, and with several: before, between and in a row) are checked against the CPU reference. |
| `VKLLM_TEST_NEMOTRON=a.gguf:b.gguf` | `nemotron_h` test: (truncated) Nemotron-H GGUFs, a path list, to check against the CPU reference. |
| `VKLLM_TEST_NEMOTRON_MTP=a.gguf:b.gguf` | `nemotron_mtp` test: (truncated) Nemotron-H GGUFs with a multi-token prediction block (nemotron-3.5-lightning), a path list: the head's drafts against the CPU reference, and speculative against plain greedy output, also after rejected drafts and split over two devices. |
| `VKLLM_TEST_QWEN4=<file.gguf>` | `qwen4` test: a Qwen 4 (`qwen4exp`) GGUF, whole (the test runs the real model), loaded twice: with the 8-bit prompt matmuls and with the float ones (the test sets `VKLLM_INT8` itself). With the float ones one batch, batches of 16 and single tokens must agree; with `VKLLM_TEST_QWEN4_REF` both must match llama.cpp. |
| `VKLLM_TEST_QWEN4_REF=<dir>` | `qwen4` test: a folder with `ids.txt` (comma-separated token ids) and `logits.bin` (llama.cpp's f32 logits after them), optionally `ids_long.txt` / `logits_long.bin` for a prompt past 2048 tokens (QSA's block selection), `prompt.txt` / `prompt_long.txt`, the text behind the ids, to check the tokenizer too, and `greedy.txt` / `greedy_long.txt`, llama.cpp's greedy continuation (comma-separated ids), which vkllm's must equal. Logits must have the same best token, every one within a fifth of the logit range and the mean difference within a twenty-fifth: this model amplifies rounding, and vkllm's own 8-bit and float runs differ by about as much. |
| `VKLLM_TEST_QWEN35=<file.gguf>` | `qwen35` test: a Qwen 3.5 or 3.6 (`qwen35` or `qwen35moe`) GGUF, whole, loaded twice like `VKLLM_TEST_QWEN4`'s: with the float matmuls one batch, batches of 16 and single tokens must agree, and with `VKLLM_TEST_QWEN35_REF` both runs must match llama.cpp. |
| `VKLLM_TEST_QWEN35_REF=<dir>` | `qwen35` test: a reference folder laid out like `VKLLM_TEST_QWEN4_REF`'s (`ids.txt`, `logits.bin`, optionally `prompt.txt`, `greedy.txt` and the `_long` variants for a second, longer prompt). Logits must have the same best token, every one within a tenth of the logit range and the mean difference within a fiftieth. |
| `VKLLM_TEST_MINICPM5=<file.gguf>` | `minicpm5` tests: MiniCPM5's GGUF, whole; with `VKLLM_TEST_MINICPM5_REF`, its tokenizer (no GPU) and, loaded with the 8-bit and the float prompt matmuls, its logits and greedy continuations against llama.cpp, and one batch, batches of 16 and single tokens against each other. |
| `VKLLM_TEST_MINICPM5_REF=<dir>` | `minicpm5` tests: a reference folder like `VKLLM_TEST_QWEN35_REF`'s, all files required (`prompt.txt`, `ids.txt`, `logits.bin`, `greedy.txt` and their `_long` variants). Logits must have the same best token, every one within a tenth of the logit range and the mean difference within a fiftieth. |
| `VKLLM_TEST_INKLING=<file.gguf>` | `inkling` tests: Inkling 2 Mini's GGUF, whole; with `VKLLM_TEST_INKLING_REF`, its tokenizer (no GPU) and, loaded with the 8-bit and the float prompt matmuls, its logits and greedy continuations against llama.cpp, and one batch, batches of 16, single tokens and a rewind against each other. |
| `VKLLM_TEST_INKLING_REF=<dir>` | `inkling` tests: a reference folder like `VKLLM_TEST_QWEN35_REF`'s, all files required (`prompt.txt`, `ids.txt`, `logits.bin`, `greedy.txt` and their `_long` variants, the long prompt past the 1024-position window). Logits must have the same best token, every one within a tenth of the logit range (the long prompt a fifth) and the mean difference within a fifth of that. |
| `VKLLM_TEST_INKLING_DRAFT=<file.gguf>` | `inkling` tests: the tag's [draft model](#speculative-decoding-with-inkling-2s-draft-model) (with `VKLLM_TEST_INKLING`): greedy output with 1, 4 and 7 drafts, and with up to 7 as the [draft length](#draft-length) tuner picks them, must equal plain greedy output, with some drafts accepted. |
| `VKLLM_TEST_INKLING_DRAFT_REF=<dir>` | `inkling` tests: `short.log`, the output of a small program on llama.cpp's API that runs its `draft-dspark` driver (the prompt's `IDS`, one `ROUND <k> pos <p> last <token> DRAFTS <ids> ACCEPTED <a> NEXT <token>` line per block of 4 drafts, the greedy `GEN` tokens), and `short.r<k>.base.bin`, round k's block logits before the Markov head. While vkllm's rounds start where llama.cpp's did, the block logits must be within a tenth of their range (mean a fiftieth) and three blocks in four must be llama.cpp's. |
| `VKLLM_TEST_VISION_PROJECTOR=<file.gguf>` | `vision` test: a [vision projector](#images-through-a-vision-projector) (Qwen, Gemma 3 or 4, LLaVA, Inkling 2) whose image embeddings are checked against `VKLLM_TEST_VISION_REF`. |
| `VKLLM_TEST_VISION=<file.gguf>` | `vision` test: the text model that goes with `VKLLM_TEST_VISION_PROJECTOR`: its logits and greedy continuation after a prompt holding the image, in one batch and in small ones (for Gemma, one batch for the image), and, if the model has a multi-token prediction head, that drafting leaves that continuation as it is. |
| `VKLLM_TEST_VISION_REF=<dir>` | `vision` test: llama.cpp's results for one image: `image.png`, `embd.bin` (its f32 embeddings), `prompt.txt` (a rendered prompt with `[img-0]`), `ids.txt` (the ids it evaluated, 4294967295 per image embedding), `logits.bin` and `greedy.txt`; optionally encoder states to compare layer by layer: before the first layer (`inp_pos_emb.bin` for Qwen, `pos_embed.bin` for Gemma 3, `pos_embd.bin` for Gemma 4, `pre_ln.bin` for LLaVA and Inkling 2) and `layer_out-N.bin`. Embeddings must be within 5% (worst row) and 1% (mean), logits as for `VKLLM_TEST_QWEN35_REF` (Qwen 4: as in its `qwen4` test) once a shift common to all logits is taken out. |
| `VKLLM_TEST_VISION_TOL=<fraction>` | `vision` test: how far logits may be from llama.cpp's, as a share of their range (default 0.1, Qwen 4 0.2; the mean difference may be a fifth of that). qwen3.6:27b needs 0.15. |
| `VKLLM_TEST_DUMP=<file>` | `vision` and `audio` tests: also write vkllm's embeddings (f32) to this file, each compared encoder state next to it (`<file>.<name>.bin`) and the text model's logits after the prompt (`<file>.logits-<n_batch>.bin`). |
| `VKLLM_TEST_GEMMA4_E4B=<file.gguf>` | `gemma4_e4b` test: a Gemma 4 E2B or E4B GGUF, whole: one batch, batches of 16 and single tokens must agree (with the float matmuls), also split over two devices with the boundary before and among the layers that reuse another layer's cache; with `VKLLM_TEST_GEMMA4_E4B_REF` the logits and greedy continuation must match llama.cpp's. |
| `VKLLM_TEST_GEMMA4_E4B_REF=<dir>` | `gemma4_e4b` test: a reference folder laid out like `VKLLM_TEST_QWEN4_REF`'s (`ids.txt`, `logits.bin`, optionally `prompt.txt`, `greedy.txt` and the `_long` variants, the long prompt past the 512-token window plus a batch). |
| `VKLLM_TEST_GEMMA4_E4B_DRAFT=<file.gguf>` | `gemma4_e4b` test: the model's [draft model](#speculative-decoding-with-gemma-4s-draft-model): greedy output with 1, 3 and 6 drafts, and with up to 6 as the [draft length](#draft-length) tuner picks them, must equal plain greedy output (it works for gemma4:26b and 31b with their drafts too). |
| `VKLLM_TEST_GEMMA4_E4B_DRAFT_REF=<dir>` | `gemma4_e4b` test: llama.cpp's draft runs (`<name>.log` with `IDS n: <ids>`, `NEXT <id>` and `DRAFTS: <ids>` lines, `<name>.draft_logits.bin` the f32 logits of each draft step); the draft's tokens must be llama.cpp's except at a near-tie, its logits within a tenth of their range. |
| `VKLLM_TEST_AUDIO_PROJECTOR=<file.gguf>` | `audio` test: a projector with Gemma 4's [audio encoder](#gemma-4-audio) (gemma4:e4b's) whose embeddings are checked against `VKLLM_TEST_AUDIO_REF`. |
| `VKLLM_TEST_AUDIO=<file.gguf>` | `audio` test: the text model that goes with `VKLLM_TEST_AUDIO_PROJECTOR`: its logits after a prompt holding the audio (in one batch, in batches of 16 and the last tokens one at a time) and greedy continuation. |
| `VKLLM_TEST_AUDIO_REF=<dir>` | `audio` test: llama.cpp's results for one sound file: `media0.<ext>`, `pcm0.bin` (its decoded f32 samples at 16 kHz, which vkllm's decoding must give to within 1e-5 of full scale, MP3 1e-4), `embd<j>.bin` (its f32 embeddings of each 30-second segment: within 1% on average, at most one row in a hundred over 5%), `prompt.txt` (a rendered prompt with `[img-0]` where the audio goes), `ids.txt`, `logits.bin` and `greedy.txt` (logits as for `VKLLM_TEST_VISION_REF`). |
| `VKLLM_TEST_QWEN35_MTP=<file.gguf>` | `qwen35_mtp` test: a Qwen 3.6 GGUF with a multi-token prediction block (qwen3.6:27b or 35b), whole: with `VKLLM_TEST_QWEN35_MTP_REF`, the trunk's pick and the head's three drafts and their logits against llama.cpp (prompts in batches of 16 and of 512); greedy output with 1, 2 and 4 drafts against plain; and drafts with one wrong token at every place, after which the recurrent states and the head's cache must match a fresh run's. |
| `VKLLM_TEST_QWEN35_MTP_REF=<dir>` | `qwen35_mtp` test: `ref.log` from llama.cpp's head run as its `draft-mtp` driver does (lines `IDS n: <ids>`, `NEXT <id>`, `DRAFTS: <ids>`) and `draft_logits.bin`, the head's f32 logits for each draft. Drafts must be llama.cpp's, logits within a tenth of their range (mean within a fiftieth). |
| `VKLLM_TEST_GREEDY_MIN=<n>` | `qwen35`, `minicpm5`, `inkling`, `vision`, `audio` and `gemma4_e4b` tests: how many of llama.cpp's greedy tokens vkllm's continuation must repeat before it may part (default: all of them). A near-tie between two tokens, such as 0.06 apart in a logit range of 38, can flip with rounding. |
| `VKLLM_TEST_DEVICES=<i,j>` | `ergo`, `qwen4`, `qwen35`, `vision`, `audio`, `gemma4_e4b`, `qwen35_mtp` and `placement` tests: the devices to load on (default: every usable one). |
| `VKLLM_TEST_PLACEMENT=a,b` | `placement` test: models (names in the model store, loaded with their draft models and projectors, or GGUF paths) to place automatically on `VKLLM_TEST_DEVICES`: the load must use the planned devices and layers with nothing in system memory, and give the same logits as `fewest`. |
| `VKLLM_TEST_WINDOW=<n>` | Loading: overrides the sliding-window size of every windowed layer (tests use it to make Gemma 3's and 4's ring caches wrap on short inputs; it changes the model's output, so not for real use). |
| `VKLLM_STREAM_MODELS=a,b` | `stream` test: mixture-of-experts models (names in the model store, or GGUF paths) that fit in VRAM. Each is loaded whole and with its [experts streamed](#experts-streamed-from-disk), and must give the same logits, bit for bit, for prompts in batches and for single tokens. (With `VKLLM_STREAM_CORE=q8` it prints what an 8-bit core changes instead.) |
| `VKLLM_STREAM_VRAM_MB`, `VKLLM_STREAM_RAM_MB` | `stream` test: the room for experts in VRAM per device (default 1500) and in system memory (default 1000): small, so that experts come and go and large batches take several passes. |
| `VKLLM_STREAM_DEVICES=<i,j>` | `stream` test: devices to split the layers over evenly (default: every usable one). |
| `VKLLM_ERGO_KEEP=<dir>` | `ergo` test: keep the tiny random [Ergo](#amazon-ergo) model and draft model it makes, with its tokens (`ids.txt`), the CPU reference's logits (`logits.bin`, f32, one row per token) and drafts (`drafts.txt`), to check the reference against another engine. |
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
  "placement": "auto",
  "host": "0.0.0.0:11434",
  "num_ctx": 8192,
  "keep_alive": "30m",
  "max_models": 2
}
```

`models` is written by `vkllm config models` and by `vkllm-ui`'s Models tab;
the rest by `vkllm-ui`'s Devices and Server tabs (or by hand).

## Where settings come from

First match wins:

| setting | `serve` | `run` / `bench` |
|---|---|---|
| devices | `--gpu`, `$VKLLM_DEVICES`, config `devices`, every GPU | `--gpu` (unless `auto`), config `devices`, every GPU |
| split | `--split`, `$VKLLM_SPLIT`, config `split`, by placement | `--split`, config `split` (only with `--gpu auto` and saved devices), by placement |
| placement | `--placement`, `$VKLLM_PLACEMENT`, config `placement`, `auto` | same |
| reference request | `$VKLLM_PLACE_REQUEST`, 2,000 + 200 tokens | same |
| context | request `num_ctx`, `--ctx`, `$OLLAMA_CONTEXT_LENGTH`, config `num_ctx`, by VRAM | `--ctx`, by VRAM (bench: fixed) |
| address | `--host`, `$OLLAMA_HOST`, config `host`, `127.0.0.1:11434` | |
| keep-alive | request `keep_alive`, `--keep-alive`, `$OLLAMA_KEEP_ALIVE`, config, `5m` | |
| models at once | `--max-models`, `$VKLLM_MAX_MODELS`, `$OLLAMA_MAX_LOADED_MODELS`, config `max_models`, `0` | |
| model dirs | `--models`, `$VKLLM_MODELS`, config `models`, default | same |

The default model directory is `$XDG_DATA_HOME/vkllm/models`
(`~/.local/share/vkllm/models`), or `%LOCALAPPDATA%\vkllm\models`.

## Logs and crash reports

Every run of `vkllm` and `vkllm-ui` writes a log file, for bug reports (the
README's [Reporting a problem](../README.md#reporting-a-problem) tells users how
to send one). The code is the crate `crates/runlog`.

**Where.** `$VKLLM_LOGS`, else `%LOCALAPPDATA%\vkllm\logs` on Windows and
`$XDG_STATE_HOME/vkllm/logs` (`~/.local/state/vkllm/logs`) elsewhere. If the
folder can't be created, or `VKLLM_LOGS=0`, nothing is logged and everything
else works as usual. A file is named
`vkllm-<date>-<time>-<command>-<process id>.log`, with the time the run started
in UTC and `ui` as the command of the desktop app. It is created by the first
line, so commands that log nothing (`list`, `logs`, `config`) leave none behind.

**What is in it.** At the top the version with its commit, the command, the
system, processor and memory, and the `VKLLM_…` and `OLLAMA_…` variables that
are set. Then lines with the seconds since the start:

* the devices, with driver, Vulkan version (at most 1.3, the newest vkllm asks
  for), VRAM and what matters for choosing kernels, and devices that fail to
  open or are lost;
* what `run`, `bench` and `serve` print to standard error about models, placement,
  memory, speeds and errors, without the per-kernel table of `--profile`;
* each model as it is opened, before it is loaded, and each generation as it
  starts, with the number of prompt tokens;
* in the desktop app, what its banner showed, and the server starting and
  stopping;
* how the run ended, as `vkllm logs` shows it.

**What is not.** Prompts, replies, images, request bodies and keys are never
handed to the log: `VKLLM_LOG_REQUESTS` and `VKLLM_DEBUG_PROMPT` only print
to the terminal, and an error that could quote a conversation (a chat template's,
or a failed request in the Chat tab) is logged without its text. Of the command
line, the names of flags and of models are shown, and of other values only
numbers, sizes, times and the words settings take (`auto`, `off`, …); the rest,
such as the prompt, `--system`, paths and `--host`, become `…`. Variables with
other values show as `(set)`. Every line then goes through a filter that
replaces

| | with |
|---|---|
| the home folder | `~` |
| the user's name elsewhere in a path, and the names of other home folders | `<user>` |
| network addresses with a port (not `127.0.0.1`, `0.0.0.0`, `[::1]` and `[::]`) | `<address>` |
| the host name given to `serve --host` | `<hidden>` |
| the user name, password and query of a link | nothing, `?…` |
| Hugging Face tokens | `<token>` |

Names of models, of their files and of folders outside the home folder stay, so
users are asked to look the file over before they post it.

**Crashes.** A panic in Rust code is logged with its thread, place, message (up
to 500 characters, without quoted text) and backtrace, whether the program ends
or, like the server after a panic in one request, goes on. A crash in native
code, mostly the graphics driver, is logged by a signal handler (`SIGSEGV`,
`SIGBUS`, `SIGILL`, `SIGFPE`, `SIGABRT`) on Linux and an exception filter on
Windows, with the address, the thread's name (Linux) and up to 48 stack frames
as `library+offset`: the library shows whose code it was, and `addr2line -Cfe
vkllm <offset>` finds the line in a `vkllm` built from the same commit in the
same way. In `serve` the thread has the name of the model it runs (on Linux a
crash in native code shows its first 15 characters), so with several models
loaded the log shows which one it was. A stack overflow shows as `SIGSEGV` with
one frame repeating, then `SIGABRT`, on Linux and as `stack overflow` on
Windows. The program then ends as it would have without the log, core dump
included. Either way it prints where the log is and where to report it. Not
caught: a program that is killed (`SIGKILL`, the Task Manager, Linux out of
memory) and Windows' fail-fast exits (`abort`, a damaged heap); their logs just
stop.

**On the disk.** Each line is written to the file at once, so it survives the
program. Before a model is loaded the file is also flushed to the disk, so that
if the driver takes the whole computer down, the log still says which model,
devices and settings it was; `VKLLM_LOAD_TRACE` ([Finding a load
crash](#finding-a-load-crash)) shows how far the load came.

**Clean-up.** When a log is created, older ones are deleted except the newest
nine, the ten newest of the rest that have a crash in them, and those of
programs that still run. Files with other names are left alone. A log is at most
4 MB (GitHub takes attachments up to 25 MB): one that gets there, as a server's
can after weeks, loses lines from its middle and keeps its first 16 KB and its
newest 2 MB. After a crash nothing is taken out any more; if the log fills up
then, only further crashes are added.

**In the code.** `runlog::note!` prints a line to standard error and logs it,
`runlog::record!` only logs it, and `eprintln!` stays for what must not be
logged.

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

## Models from Hugging Face

`vkllm pull`, `vkllm run`, the Pull button of `vkllm-ui` and the server's
`/api/pull` take models from Hugging Face repositories that hold GGUF files
(`registry/src/huggingface.rs`). A model is named like in Ollama:

| name | model |
|---|---|
| `hf.co/<owner>/<repository>` | `Q4_K_M` if there is one, else the one Hugging Face chooses; of split and gated models, the largest with 4 bits, else 5, 6, 8, 3 or 2 |
| `hf.co/<owner>/<repository>:<quantization>` | that one, such as `Q8_0`, `UD-Q4_K_XL` or `BF16`, in upper or lower case |
| `hf.co/<owner>/<repository>:<file>.gguf` | that file, for names without a quantization or with the same one twice; of a split model, any of its files |
| `huggingface.co/…` in place of `hf.co/…` | the same |
| `https://huggingface.co/<owner>/<repository>` | the repository; links to its files tab (`/tree/main`) work too |
| `https://huggingface.co/<owner>/<repository>/blob/main/<file>.gguf` | that file, also as the download link (`/resolve/main/…`) |

`vkllm pull --list <name>` shows what there is, and so do **Show quantizations**
in the app and the error for one that doesn't exist. The model keeps the name it
was pulled by, `hf.co/…`, in `vkllm list`, the app and the API; `vkllm cp` gives
it a shorter one.

**What is checked first.** Hugging Face has many models vkllm can't run. So
before a download, vkllm reads the header of the model file (a few megabytes)
and stops if it doesn't support the architecture or the format of some of the
weights (`engine::check`). It also stops if the drive has less room than what is
left to download. `*` in the list, and `not supported yet` in the app, go by
the quantization's name alone.

**What is downloaded.** The model file, and the repository's vision projector if
it has one (the 16-bit one of several), even for a model whose images vkllm
doesn't support yet; it then runs as a text model. Hugging Face also gives the
chat template in Ollama's form where it can convert it; otherwise the one in the
GGUF file is used (see `prompt.rs`). Draft models are not downloaded along: get
the file yourself, and use `vkllm run <file.gguf> --draft <draft.gguf>` or
`vkllm link --draft`. Every file is checked against the SHA-256 Hugging Face
gives for it, and an interrupted download goes on where it stopped when the
model is pulled again.

**Split models** (`…-00001-of-00003.gguf`) are one model in the list, and all
their files are downloaded. Hugging Face's registry interface, which the other
downloads use, refuses them, so vkllm takes the files from the repository and
writes the manifest itself: the first file is the model layer, and each further
one a layer of type `application/vnd.vkllm.image.model.part`, in order. Ollama
doesn't know that type, so an Ollama that shares the model folder can't run
these models. Split models from Ollama's own registry have a model layer
(`application/vnd.ollama.image.model`) for each file, in order, and run too
(`LocalModel::model_parts` in `registry/src/store.rs`).

**Gated and private repositories** need an access token of an account that may
read them. For a gated one, first accept its terms on its page. vkllm uses the
token Hugging Face's own tools use: `$HF_TOKEN`, else the file `hf auth login`
writes (`$HF_TOKEN_PATH`, `$HF_HOME/token`, `$XDG_CACHE_HOME/huggingface/token`
or `~/.cache/huggingface/token`). It sends the token to huggingface.co only,
over HTTPS, after an answer without it was refused; the file servers that
huggingface.co redirects to don't get it. It never saves the token, and no
message or log shows it, only where it came from. `/api/pull` uses the
token of the account the server runs under, so whoever can reach the server's
API can have it download what that account may read.

**Limits.** Only GGUF files work, not the safetensors files of the original
repositories; look for a repository with GGUF in its name. Only the `main`
branch is read. Files of the same name in different folders of a repository
can't be told apart: download the one you want yourself, and add it with `vkllm
link`.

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

A part that matches nothing, or matches an unusable device, is an error. With
`--split` the order of the spec is the order of the layer split; [automatic
placement](#automatic-placement) picks the devices and their order itself
(keeping the spec's order apart from the output device), and [legacy
placement](#legacy-placement) moves the fastest device last. FLUX.2 [klein] uses only the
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
is the sum of each device's share: spreading a model wider adds hand-offs,
not speed. Prompts are the exception: their [micro-batches are
pipelined](#pipelined-prompts-across-devices), so several devices compute at
once. While one device computes, the next one's commands are already being
recorded.

How the ranges are chosen (`engine/src/placement.rs`, `engine/src/model/place.rs`):

1. **Explicit `--split`**: one value per selected device, all ≥ 0, at least one
   > 0. Layers are dealt out in order so each device's share of layer bytes
   (weights + KV cache) matches its share of the values; the last device takes
   whatever is left. A device whose range comes out empty is not used, except
   the last.
2. **[Automatic placement](#automatic-placement)** (default with 2+ devices
   and no `--split`; `--placement auto` or `fewest`): every set of the selected
   devices that holds the model is predicted, and one is picked.
3. **[Legacy placement](#legacy-placement)** (`--placement legacy`, and where
   automatic placement can't work: a device without GPU timestamps, a speed
   test that fails, or a model that fits in no set of devices): devices filled
   by measured read speed, else by free memory.

`--split` and a single device place exactly as before automatic placement
existed.

### Automatic placement

The planner predicts, for every arrangement of the selected devices that
holds the model, the time of a **reference request**: a 2,000-token prompt
and 200 generated tokens (`$VKLLM_PLACE_REQUEST=prompt,generated` changes
it), close to coding and agent work. Then:

* `auto` (the default) uses the **fastest arrangement**, unless one with
  fewer devices comes within 3% of it (in requests per second): closer than
  that, the predictions can't tell them apart, and fewer devices leave the
  others free. So three cards 14% faster than one and 6% faster than two
  give three; three cards 2% faster than two give two. Among arrangements
  with that many devices, the fastest wins; within 0.5% of each other
  (identical cards), the selection order decides. To keep a card out of
  automatic placement, leave it out of `--gpu` (or untick it in
  `vkllm-ui`'s Devices tab).
* `fewest` uses as few devices as hold the model, the fastest of those.
* `legacy` places as vkllm did before ([Legacy placement](#legacy-placement)).

The setting comes from `--placement` (`run`, `bench`, `serve`, `place`), else
`$VKLLM_PLACEMENT`, else the config file's `placement` (which `vkllm-ui`'s
Devices tab saves), else `auto`.

**Candidates.** Every non-empty subset of the selected devices, with each
member as the output device (the one holding the output matrix, last in the
pipeline); the others keep their order in `--gpu`. Three devices give 12
candidates. For each, layer ranges start from three arrangements (as many
layers as fit on each device from the front, the same from the back, and
shares in proportion to each device's prompt speed, clamped to memory), and
one boundary at a time moves by one layer while the predicted time improves.

**Memory.** Every device's layers (weights and KV cache or recurrent state),
its scratch buffers (counted as `Shard::create` allocates them), and on the
output device the output weights, a prediction head, an image or audio
encoder and the draft model's room must fit in 95% of its free memory. With
the automatic context (no `--ctx`, no `num_ctx`), each candidate gets the
largest context it holds: the size wanted from all selected devices' VRAM
(see [Context length](#context-length-truncation-and-context-shift)), capped
at the training context, shrunk in steps of 1,024 tokens down to 4,096. A
fixed context that a candidate can't hold rules it out. A one-card
arrangement can therefore have a much shorter automatic context than a
two-card one (qwen3-coder:30b: 24,576 tokens on one 24 GB card, 251,904 on
two); `place` shows each.

**Rules.** Some boundaries are not allowed:

* A draft model runs on the output device and reads layers there: Gemma 4's
  [draft](#speculative-decoding-with-gemma-4s-draft-model) reads the caches of
  the last sliding-window and the last global layer, so the output device
  starts at or before the earlier of them; Inkling 2's
  [DSpark draft](#speculative-decoding-with-inkling-2s-draft-model) reads
  states from across the model, so the whole model and the draft stay on one
  device. When no arrangement holds the model with the draft's room and rule,
  the model is planned again without them and the draft model isn't loaded
  (a note says so; `place` says `the draft model doesn't fit beside the
  model`).
* Gemma 4 E2B/E4B's layers that reuse an earlier layer's KV cache stay on the
  device of the layers they read.
* Inkling 2's loop core (the layers that run once per pass) stays on one device.

**Device speeds.** Each GPU's speed profile is measured once (a few seconds,
after half a second of warm-up, since an idle GPU runs at low clocks) and
cached in `devices.json` in `$VKLLM_CACHE`, keyed by the device's UUID,
driver, VRAM size and vkllm's version: a driver update or a new vkllm
measures again. It is measured the first time a load of two or more devices
needs it, or by `vkllm devices --measure` or the UI's **Measure speed**. It
holds:

* matrix-vector read rates per weight type (one token: the bytes of weights
  read per second);
* dense prompt products per weight type at 16, 32, 64, 128, 256 and 512
  tokens, for matrices of 1,024, 4,096 and 16,384 rows (multiply-adds per
  second; through the 8-bit path where the load would use it), and expert
  products (64 experts, 4 per token) at the same token counts;
* the prompt attention rate (`flash_prefill`);
* the GPU time a small kernel adds, a submission's round trip, and copies
  between VRAM and host memory (the hand-off path).

**Layer timing.** The profile alone misses what dominates many layers' time:
fixed costs per kernel (expert routing, attention set-up) and the host's time
recording commands. So the first time a model is planned on a type of
device, one real layer of each kind (by kind, attention type, head size and
tensor names: e.g. Gemma 4's sliding-window and global layers) is loaded
alone and run: the reference prompt in batches of `--batch` tokens and in
pipeline micro-batches, then generated tokens at the prompt's end, on the
token embeddings of a short sample of prose and code (random input would
spread a mixture of experts' tokens over every expert, which real text
doesn't, and runs slower). Each step's submission and host copies come off;
a second run of two neighbouring layers of one kind measures what a device
pays once per step, which comes off each layer too. Every layer's predicted
times are then scaled by how far its kind's measured layer was from its own
prediction. Identical cards share the timing. It is cached in `layers.json`
in `$VKLLM_CACHE` (the newest 64), keyed by the model file (path, size,
modification time), the device type (name, driver, 8-bit path), vkllm's
version, the reference request, the batch and the micro-batch; it takes a
few seconds per kind of layer and device type, once.
`$VKLLM_LAYER_TIMING=0` skips it (the planner then predicts from the profile
alone, which overrated generation on mixture-of-experts models by up to 67%).
A device whose timing fails is predicted from its profile, with a note.

**Score.** For a candidate of `k` devices, where device `d` holds layers `L_d`:

```text
T_gen    = Σ_d ( rec_d + Σ_{l∈L_d} gen(d, l) + submit_d + copies_d ) + output
T_prompt = Σ_batches ( Σ_l prompt(d, l, batch) + submit_d )              (k = 1)
         = Σ_waves ( max_{active d} ( start_d + stage(d, micro-batch) ) + submit )  (k ≥ 2)
score    = T_prompt(P tokens) + G · T_gen
```

`gen(d, l)` is the layer's GPU time per token (measured, or the bytes it reads
per token at the device's rates plus its kernel launches) and `rec_d` the host
time recording device `d`'s commands; the engine records one device's commands
while the one before computes, but runs on one, two and three cards showed no
gain from that, so recording counts in full. `prompt(d, l, n)` is the layer's
products at the device's rate for `n` tokens and its attention, scaled by the
layer timing. Gemma 4 E2B/E4B's layers that reuse an earlier layer's KV cache
cost one generated token per batch instead: they add nothing to a cache, so on
the output device (where they always are) a prompt batch runs them on its last
row alone. On two or more devices the prompt runs in micro-batches
([pipelined](#pipelined-prompts-across-devices)); in wave `w` device `i` works
on micro-batch `w − i`, starting once the host has recorded the devices before
it (`start_d`), and copies its input from host memory and its output back.

**Other models.** A load beside other models, or for a share of the devices,
also counts what the models cost each other: see [Several models at
once](#several-models-at-once).

**Loading.** The candidates are tried in their ranked order, with nothing
allowed in system memory: one that fails to allocate (the free memory changed,
or the estimate was short) is skipped with a note, and the next is tried; the
placement line then says how many were skipped. When none loads, or none
holds the model, the model is placed by [legacy placement](#legacy-placement),
with what doesn't fit in system memory (and a warning), as before.

**How good the predictions are.** Checked with `vkllm bench -p 2000 -n 128`
on 17 models and three cards of two kinds, on one, two and three of them: the pick's
predicted prompt and generation speeds came within 10% of the measured ones
for most models, and within 20% for all but two (whose predictions were up to
28% too fast). No pick was slower on the reference request than what
[legacy placement](#legacy-placement) chose on the same cards. The planner
ignores speculative decoding (it predicts plain generation).

**Seeing it.** `vkllm place <model>` shows the whole table without loading
the model; `$VKLLM_VERBOSE` prints it at each load; `run`, `bench` and the
server's log print the placement line (see [`run`](#vkllm-run-model-prompt)).

### Legacy placement

`--placement legacy`, and the fallback when automatic placement can't work:

1. **Speed-aware**: at load each device's read rate is measured (F16
   matrix-vector products over 32 MB, best of 6, at 1 and 4 rows per
   subgroup). If the fastest is more than 5% faster than the last device, it
   is moved to the end, because the output matrix is read every token. Then
   devices are filled fastest first, each up to 85% of its free memory (minus
   scratch, and minus the output weights on the last device). Devices within
   5% of each other form a group; within a group only as many devices as
   needed are used (the output device first, then by free memory), sharing
   layers in proportion to free memory. Devices that get no layers are
   dropped, so a small model runs on the fastest GPU alone. An image encoder
   on the output device (a vision projector's, or Llama 3.2 Vision's) must fit
   there too, but doesn't count when layers are shared out: it costs no time
   per token, and moving layers for it would unbalance the pipeline
   (gemma4:31b's prompts on two P40s ran 3.6% slower when its 1.2 GB
   projector moved two layers off the output device). Inkling 2 with its
   draft model goes whole onto the last device when it fits there.
2. **By free memory**: if a device can't be timed (no GPU timestamps) or the
   model doesn't fit at 85%, layers are shared in proportion to each device's
   free memory after scratch (and the output and image encoder on the last
   device).

Reading speed alone misjudges mixed cards: a card can read memory faster than
another and still compute prompts at half its speed. Legacy placement put
models on such a card and one of the others, which ran slower than the other
card alone (gemma4:26b: 541 tok/s prompt instead of 599, 2,000 tokens).

## Memory: weights, KV cache and scratch buffers

Per device, in allocation order:

* **Weights**: each tensor in its quantized format, split into row chunks that
  fit one storage-buffer binding (≤ 1 GiB, and the device's limit); expert
  tensors are split into chunks of whole experts of at most one
  [allocation block](#allocation-blocks) (64 MiB). Some formats
  are repacked on upload (unaligned blocks unpadded; Q4_K and Q6_K widened with
  pre-multiplied scales, see [weight layouts](#weight-layouts-q4_k-q6_k-iq4_nl-iq2_xxs-nvfp4)).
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
  [ring caches](#ring-kv-caches-gemma-3-and-4-inkling-2). The kernels that write
  the cache round to the nearest f16, ties to even (`shaders/half.wgsl`).
  WGSL's `pack2x16float` alone leaves the rounding to the driver, and Mesa's
  for AMD cards (RADV) cuts the extra bits off: every key and value came out a
  little too small, with up to twice the error. Nemotron-H's Mamba2 blocks
  have no KV cache but a fixed-size f32 state instead (`(d_conv − 1) ×
  (d_inner + 2 × n_group × d_state)` convolution inputs plus `d_inner ×
  d_state` scan values: 4.3 MB per block for nemotron-3-nano:4b, whatever
  the context), and its FFN blocks have neither. The Gated DeltaNet layers of
  Qwen 3.5, 3.6 and 4 likewise keep a fixed f32 state (`(d_conv − 1) × (2 ×
  key_dim + value_dim)` convolution inputs plus `n_v_head × head_dim²`: 2.2
  MB per layer for qwen3.6:35b and qwen4:35b-a3b, 3.3 MB for qwen3.6:27b),
  and only their full-attention layers (one in four) have a KV cache. Qwen
  4's full-attention layers add the pooled QSA
  keys (`(n_ctx / 4 + 1) × 128` f32, 0.5 KB per 4 positions) to their KV
  cache, and its Engram layer keeps 9 positions of convolution history
  (0.3 MB); see
  [recurrent state](#recurrent-state-nemotron-h-qwen-35-36-and-4). With a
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
  logits for 5 rows. Qwen 3.5 and 3.6 add per token the linear attention's
  projections (q, k, v and z), convolution output, beta/alpha and
  recurrence output, the full attention's query/gate projection, and for
  `qwen35moe` the shared expert's output and gate logit. Qwen 4's hidden
  state is 4 streams wide, so its `x`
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

Everything in system memory that the GPU reads (staging buffers, inputs,
whatever didn't fit in VRAM) is in *CPU-cached* memory (`pick_type` in
`gpu/src/memory.rs`). The other kind drivers offer, uncached and
write-combined, was used until 2026-12 and is not safe to rely on: cards read
it without asking the CPU's cache, and what the CPU just wrote can still be in
there. The card then gets the zeros the memory held before, in whole 64-byte
cache lines, until the CPU's cache lets go of the new data a moment later.
Nothing reports that; a weight or an input is simply wrong. It doesn't depend on
the card or its driver, only on the memory being new: it must have come from the
operating system just before. Linux's AMD driver keeps freed uncached memory for
the next program, so there it shows up once and then stays away until that
memory is given back. Seen on a first-generation Ryzen (1700) with Linux 7.0;
whether the CPU or the kernel is to blame isn't known. Copies of 4 to 256 KB of
new data that arrived wrong:

| system memory | Radeon RX 590 (Mesa RADV) | Tesla P40 (NVIDIA 580.178.04) |
|---|---|---|
| uncached, new | 57 of 56,890 | 23 of 25,678 |
| uncached, used before | 0 of 56,890 | |
| uncached, new, with a store fence (`sfence`) before the copy | | 7 of 16,594 |
| uncached, new, with the CPU's cache flushed (`clflush`) before the copy | 0 of 56,754 (up to half of it used before) | 0 of 25,420 |
| cached | 0 of 113,780 | 0 of 29,330 |

In a model, loading a tiny one over and over and evaluating it gave wrong logits
on a P40 in 41 of 464 runs with uncached memory, and in none of 674 with cached
memory. The kernel test `new_data_reaches_the_gpu` looks for this: with uncached
memory it failed on the P40 in 20 of 20 runs, but never on the RX 590, whose
driver gave it used memory.

Cached memory isn't slower: on the RX 590, prompts and generation (Llama 3.2
1B, Gemma 3 4B, Qwen 2.5 7B) run within 1% of the speed with uncached memory,
and weights read from system memory come over PCIe x1 at 0.3 to 0.4 GB/s from
both kinds.

NVIDIA's Linux driver 580.178.04 sometimes fails to create a device on a P40
(`VK_ERROR_INITIALIZATION_FAILED` or `VK_ERROR_DEVICE_LOST`, with an `Xid 13` or
`Xid 32` in the kernel log) and succeeds on the next try, so vkllm tries up to
four times (`gpu/src/device.rs`). Each failed try is in the
[log](#logs-and-crash-reports). Other errors, such as a lack of memory, are not
tried again.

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
Q4_K/Q6_K blocks were widened on upload ([layouts](#weight-layouts-q4_k-q6_k-iq4_nl-iq2_xxs-nvfp4)),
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

The [log](#logs-and-crash-reports) every run writes names the model, the
devices and the placement; it is on the disk before a load starts, but doesn't
follow the load's steps.

## Experts streamed from disk

A mixture-of-experts model uses a small part of its weights for each token:
Amazon Ergo is 368 GB as a 2-bit GGUF, of which every token needs the same 42
GB, or 22 GB once those are 8-bit, plus 504 of its 16,128 experts of 19.7 MB. vkllm can
keep what every token needs (the *core*) on the GPUs and read experts from
disk when a token is routed to them (`engine/src/model/stream.rs`,
`engine/src/stream_io.rs`). The results are the same, bit for bit, as with all
experts in VRAM and the core kept in the same types; only the speed differs.

| flag | variable | default | meaning |
|---|---|---|---|
| `--stream-experts <MODE>` | `VKLLM_STREAM_EXPERTS` | `auto` | `auto`: when the model doesn't fit in the selected devices' VRAM. `on`: always (mixture-of-experts models only). `off`: never; what doesn't fit goes to system memory, as for other models. |
| `--stream-ram <SIZE>` | `VKLLM_STREAM_RAM` | ¾ of what is free | Most system memory to cache experts in. `0` turns this cache off. The default leaves at least 6.4 GB free when loading. |
| `--stream-vram <SIZE>` | `VKLLM_STREAM_VRAM` | what is left | Most VRAM per device to keep experts in. |
| `--stream-core <TYPE>` | `VKLLM_STREAM_CORE` | `auto` | How the core is kept: `q8` converts its 16- and 32-bit matrices to 8-bit (Q8_0) as they are loaded, which leaves more room for experts, and `file` keeps them as they are in the file. `auto` is `q8` for Ergo and `file` for all others. |
| `--stream-mirror <FILE>` | `VKLLM_STREAM_MIRRORS` | none | A copy of the model on another drive (of a split model, its first file), to read from both at once. Repeatable; the variable takes a path list. |

Sizes are bytes, or have a unit: `16G`, `1500M` (powers of 1024).

**An 8-bit core** halves what a 16-bit one takes. Ergo's is 42 GB, which would
leave 48 GB of VRAM with 4 GB for experts; as 8-bit it leaves 23.5 GB. On 256
tokens of text that cost nothing measurable: a mean loss of 1.195 against 1.199
with the file's BF16, a Kullback-Leibler divergence of 0.0014 between the two
and the same first choice for 253 of the tokens. Other models may mind more (on
gpt-oss:20b the divergence was 0.09, and 4 of 26 first choices changed), so
there it is only done when asked for.

**What happens in a step.** Each device has a *bank* of expert slots in the
VRAM the rest of its layers leaves free. After a layer's router has run, the
GPU stops, the CPU looks up the experts chosen, and those not in a slot are
uploaded, from the cache in system memory or as the drive delivers them, piece
by piece, so that little is left to upload when the last one is read. The
expert products then run on slot numbers instead of expert numbers. A prompt
batch that needs more experts than there are slots to spare runs its products
in several passes, each with the experts that are in.

**Long prompts.** 512 tokens of text use about 84% of Ergo's experts, so batch
after batch would read most of the model each time. Instead every layer takes
up to 4,096 tokens (`WIDE_BATCH`), in pieces of `--batch`, before the next
layer starts, and reads each of its experts once for all of them: they keep
their slots until the last piece has passed, if there are enough. The hidden
states wait in a buffer of their own between layers; everything else stays the
size of one piece. This covers the architectures that run on the common
transformer code (Ergo, gpt-oss, Qwen 3 MoE, Gemma 4 26B); the others, and
Ergo with its draft model, take `--batch` tokens at a time, where a larger
`--batch` helps in the same way for more VRAM.

**Which experts stay** is decided by recent use: each use adds to an expert's
score, and a use counts half after a number of tokens that follows the size of
the caches: 3 times as many as they could hold all experts of (13 for Ergo with
44 GB of cache), within 4 and 512. A new expert takes the slot of the one with
the lowest score, so experts used once replace each other and those the text
keeps coming back to stay. Replaying the experts Ergo picks for 1,024 tokens of
text through caches that hold 14% of them, 36% of the uses need the drive with
this rule, 52% when uses count half after 512 tokens, and 19% if the caches
could see into the future. System memory holds the best of those the bank
doesn't.
If the file lists the experts to load first
(`{arch}.expert_preload_order`), system memory is filled with those, then with
others, in the background while nothing else is read.

**System memory.** The cache gives memory back when other programs need it: it
is checked once a second while the model runs, and keeps 1.6 GB free. Files are
read past the operating system's own cache (`O_DIRECT` on Linux, unbuffered
reads on Windows), which would only hold second copies.

**Reading.** Eight threads read pieces of 2 MB, enough to get a drive's full
speed. Each piece goes to the GPU as soon as it is there. With mirrors, each expert is read from the drive expected to deliver it
first, going by the speed of each so far, so a slow drive helps without holding
up a fast one. A RAID 0 of the drives does the same without a second copy.

**Loading** reads the core through the operating system's cache, with a thread
that stays up to 256 MB ahead (`ReadAhead` in `gguf/src/lib.rs`), so that the
drive goes on while weights are converted to 8-bit and uploaded.

**A failing drive.** A read is tried three times and then ends the request with
an error that names the file; the model stays loaded and the next request tries
again. Weights the model reads later on (rows of the token embedding) aren't
read through a memory mapping either, since a mapped page a drive can't deliver
would kill the process.

**Placement.** All selected devices get layers in proportion to their free
VRAM, so that each can hold about the same share of its layers' experts. A
device with less than a quarter of the largest one's free VRAM is left out,
unless `--gpu` names it: its buffers would take most of what it adds. An
automatic context is at most 32,768 tokens, and its KV cache at most a tenth of
the VRAM, because every token of it takes room from experts. `--ctx` sets
another. `--split` sets the shares of the layers as for other models;
`--placement` has no say.

`run -v`, `bench` and the server's log say where the experts came from:

```text
experts: 40050 used, 39% in VRAM, 10% in system memory, 51% from disk (404.7 GB), waited 1155.4s; caching 23.0 GB in VRAM and 20.0 GB in system memory of 317.6 GB
```

**Speed** is the drive's as long as experts are missing. Ergo on two 24 GB cards
with 32 GB of system memory, from a drive that reads 350 MB/s:

| | |
|---|---|
| Loading | 2 minutes |
| A prompt of 70 tokens | 7 minutes |
| A prompt of 3,643 tokens | 20 minutes |
| Each token of the answer | 12 seconds (6 of 10 experts were cached; the others are 4 GB) |

Tokens the model still has from the request before aren't read again, so a
follow-up question only costs its own tokens. `serve --keep-alive` with a long
time (or `-1`) keeps it loaded in between.

## Several models at once

`vkllm serve` keeps several models loaded, for example an orchestrator and the
agent it calls, and lets them answer at the same time. Each model has a thread
of its own, which loads it, runs its requests one after another and unloads
it. A scheduler thread decides what they do (`crates/server/src/scheduler.rs`).

**How many** is up to `--max-models`:

* `0` (the default) loads as many as fit. A model that has the devices to
  itself is loaded as ever, with the longest context they hold, which can
  leave no room for a second one: it then takes the first one's place. If the
  first is wanted again before its keep-alive would have ended, and the
  weights of both fit in 90% of the devices' VRAM, vkllm takes it that they
  are used together: from then on, until no model is left, each is loaded for
  its share of the VRAM. So the first exchanges cost a few loads.
* `2` or more loads at most that many, each for its share of the VRAM from the
  first load on. Use this when you know how many models you want side by
  side: there are no loads to find it out, and the first one leaves whole
  devices to the others.
* `1` unloads a model before the next one loads, as vkllm did before it could
  load several.

**A model's share.** With `n` models to share the VRAM, the automatic context
(no `num_ctx`, no `--ctx`) is what a model alone gets with 1/n of the
devices' VRAM (see [Context
length](#context-length-truncation-and-context-shift)), but at least 16,384
tokens, and never more than one alone gets. A model that is loaded beside
others must fit with at least half of that (at least 4,096, and 32,768 is
always enough), entirely in VRAM: it never goes partly to system memory, nor reads its experts from disk. If it
doesn't fit, the log says what it needs and what is free, and another model
makes room. An explicit `num_ctx` or `--ctx` is kept as given for every
model, so a long one may leave no room for a second model.

| VRAM of the devices | alone | two models | three models |
|---|---|---|---|
| 24 GiB | 32,768 | 16,384 (at least 8,192) | 16,384 (at least 8,192) |
| 48 GiB | 262,144 | 32,768 (at least 16,384) | 16,384 (at least 8,192) |
| 72 GiB | 262,144 | 32,768 (at least 16,384) | 32,768 (at least 16,384) |
| 96 GiB | 262,144 | 262,144 (at least 32,768) | 32,768 (at least 16,384) |

**Where they go.** Models on devices of their own don't slow each other down;
on the same device, each submission waits for the other model's. [Automatic
placement](#automatic-placement) counts that in:

* The devices the loaded models use count as slower. A model keeps device `d`
  busy for the share of its weights that is there, `busy_d` (added up over the
  loaded models), and a candidate's GPU times on it count `1 + busy_d` times.
* The candidate slows the loaded ones down as much: with `share_d` of its own
  weights on device `d`, its score counts `1 + Σ_d busy_d · share_d` times.
  For two models with half of their layers on each of two P40s that is 1.5
  times as long; measured: 1.4 and 1.65 times.
* While `m` more models are to come (`--max-models`), a candidate's part of
  the devices is `1/(m + 1)`, by free memory. One on devices with more than
  that leaves the others too few of their own: its score grows with it, up to
  twice for one that uses all of them.
* Only the candidates with the longest context compete, when the VRAM is
  shared.

`vkllm place --max-models 2 <model>` shows the result for the first model. A
fixed `--split` puts every model on the devices as it says. With
`--placement legacy`, layers follow the free memory, and the models meet on
most devices.

**Who makes room.** When a model doesn't fit beside the loaded ones:

1. idle models give up the [snapshots](#kv-cache-prefix-reuse-and-snapshots)
   of earlier prompts, and the load is tried again if that freed anything;
2. the idle model that was used least recently is unloaded; if all of them are
   answering, the least recently used one, once it is done. This repeats until
   the new one fits or is alone. A model alone may use system memory or read
   its experts from disk, as ever.

A model that has to go still answers the requests that came before the one
that needs its place, and none that came later: two models that don't fit
together take turns in the order of their requests.

**Models that need the devices to themselves**: [image
models](#image-generation), and every model with `--stream-experts on` (which
keeps experts in all the VRAM there is). They wait for the others to be done
and unload them; the next model unloads them in turn. With `auto`, a
mixture-of-experts model that doesn't fit beside the others is tried alone
first, and [streams](#experts-streamed-from-disk) only if it doesn't fit then.

**In the API.** `/api/ps` lists every loaded model, the one that stays longest
first; `keep_alive` counts for each on its own, and `keep_alive` 0 unloads the
model of that request only. The log names the devices and the neighbours at
each load (`loaded gemma4:26b in 52.45s on device 4, context 32768, beside
qwen3-coder:30b`). One model loads at a time, while the others go on
answering. [Automatic placement](#automatic-placement)'s one-time
measurements (a new device, or a new model on a type of device) need quiet
devices: other models pause between two steps while they run (a few seconds
each), so that the results that are kept are right. They also pause while a
load times the kernels it can choose from on each device (well under a second,
see [Kernel selection](#kernel-selection)).

**Speed.** A GTX 1070, a GTX 1660 SUPER, an RX 590 and two P40s with
`--max-models 2`: a new prompt of 2,100 tokens and 200 generated tokens, sent
to each model alone and to both at the same time (both loaded all along).

| loaded together | on | prompt tok/s, alone / both | generated tok/s, alone / both |
|---|---|---|---|
| qwen3-coder:30b | 1070, P40 | 554 / 618 | 43.7 / 44.0 |
| gemma4:26b | other P40 | 537 / 563 | 32.1 / 32.2 |
| qwen3.6:35b | 1070, 1660 SUPER, P40 | 603 / 633 | 36.3 / 36.1 |
| qwen3-coder:30b | RX 590, other P40 | 454 / 471 | 42.3 / 42.7 |

So two models on GPUs of their own cost each other nothing (the differences are
noise). With qwen3-coder:30b and gemma4:26b both spread over the same two P40s
instead, each ran at 51 to 72% of its speed alone. A model
alone on all the devices reads prompts faster than one with half of them
(qwen3-coder:30b: about 780 tok/s on both P40s): that, and the shorter
context, is what `--max-models 2` costs while only one model is in use. With `0`
the first model loses nothing, but one loaded beside it gets only what is left,
even while the first is idle: gemma4:26b beside qwen3.6:35b read prompts at 555
tok/s instead of 720 and generated 29 instead of 31. In exchange, going back to
the first takes no loading (a minute or more here). `--max-models 1` is for
those who use one model at a time and want all the devices for it. Three models
(qwen3.6:35b, qwen3-coder:30b and gpt-oss:20b) also fit in these 72 GB (67 GiB) and
answered together at 24, 30 and 36 tok/s, sharing some of the cards.

## Context length, truncation and context shift

`n_ctx` 0 (the default) means: by total VRAM of the selected devices, like
Ollama: 4,096 tokens under 24 GiB, 32,768 under 48 GiB, 262,144 above, never
more than the model's training context, and at least 16. Models that [share the
devices](#several-models-at-once) get what their share of the VRAM gives. If the model and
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

## Ring KV caches (Gemma 3 and 4, Inkling 2)

Gemma 4's sliding-window layers only ever look 1,024 positions back (Gemma 3's
512 for 270M and 1B, 1,024 from 4B up, Inkling 2's 1,024), so their caches hold
`min(n_ctx, window + n_batch)` positions as a ring: each batch writes
its keys before attending, and the extra `n_batch` slots keep every query's
window intact. For gemma4:31b at 32K context that is about 1.3 GB for the 50
sliding layers instead of 27 GB. Global layers keep the full context.
(Gemma 4 E2B and E4B: windows of 512, and their last layers have no cache
of their own, see [Gemma 4 E2B and E4B](#gemma-4-e2b-and-e4b). Inkling 2's
short convolutions keep their inputs in rings too, 64 positions per layer
run, which limits rewinding further, see [Inkling 2 Mini](#inkling-2-mini).)

The ring has two consequences:

* the cache can only be rewound (a new prompt that diverges from the cached
  one, or a context shift) while the window of the new end is still in the
  ring: by at most `n_batch` tokens from the furthest position written.
  Further back, the whole prompt is recomputed (`Model::truncate` returns 0,
  and generation, including the context shift, starts again from there);
* snapshots (below) are off for these models.

## Recurrent state (Nemotron-H, Qwen 3.5, 3.6 and 4)

Nemotron-H's Mamba2 blocks carry a state from token to token instead of a KV
cache: the last `d_conv − 1` inputs of the causal convolution and the scan's
`d_state` values per inner dimension. The Gated DeltaNet layers of Qwen 3.5,
3.6 and 4 do the same (the convolution's last inputs and a `head_dim ×
head_dim` matrix per value head, see
[Qwen 3.5 and 3.6](#qwen-35-and-36-gated-deltanet-hybrid)), and so do Qwen
4's Engram convolution history and pooled QSA block keys (see
[Qwen 4](#qwen-4-hyper-connections-gated-deltanet-qsa-engram)).
It has the same size at any context
length (the pooled keys excepted), but it only moves forward:

* the cache can't be rewound at all. A prompt that shares a prefix with the
  cache and continues it reuses the cache; anything else (a diverging prompt,
  the same prompt again, which needs its last token re-run, or a context
  shift) recomputes from position 0 (`Model::truncate` returns 0). Chat turns
  usually diverge where the template drops the earlier turn's reasoning, so
  each turn re-reads the conversation, as with llama.cpp. The one exception
  is speculative decoding with a multi-token prediction head
  ([Nemotron 3.5](#multi-token-prediction-nemotron-35),
  [Qwen 3.5 and 3.6](#multi-token-prediction-qwen-35-and-36)): its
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
  used goes; each lives in VRAM, else in system memory as long as an eighth of
  that stays free, else in the place of the least recently used ones, else
  isn't kept. A model that needs room beside others makes idle ones drop
  theirs;
* models with [ring caches](#ring-kv-caches-gemma-3-and-4-inkling-2) (Gemma 3 and 4,
  Inkling 2) keep no snapshots and reuse a prefix only within the ring's reach; models
  with a [recurrent state](#recurrent-state-nemotron-h-qwen-35-36-and-4) (Nemotron-H, Qwen 3.5, 3.6 and 4) keep no
  snapshots and reuse a prefix only when the prompt continues the whole cache;
* with [images through a projector](#images-through-a-vision-projector), a
  prefix counts past an image only if the request has the same image in the
  same place, and (Gemma) never ends inside an image;
* with [Llama 3.2 Vision](#llama-32-vision), a prefix counts past an image
  token only if it was computed with the request's image for that token (or,
  for a request without images, an image the cross-attention caches hold);
  snapshots remember their images, and continuing one whose images the
  caches don't hold re-runs the encoder.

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

IQ4_NL's 16 non-linear levels are looked up in workgroup memory: every
matmul kernel first calls its format's `quant_init` (empty for the other
formats), which fills a 16-float table and waits at a barrier. With the
levels picked out of a packed constant instead, the expert products of
inkling-2-mini read IQ4_NL weights at 106 GB/s on a Tesla P40 against
Q4_0's 204 (same layout, the arithmetic was the limit); with the table, at
202 GB/s, and generation went from 18.5 to 21.5 tok/s. With 16 entries in
16 banks, a subgroup's lookups never conflict. IQ4_XS weights run on the same
kernels (`kernel_type` in `kernels.rs`), and placement uses IQ4_NL's measured
speeds for them.

### Prompt matmuls: large, small and 8-bit

For `n` tokens in a batch:

| condition | kernel |
|---|---|
| `n = 1` | matrix-vector (above) |
| 8-bit path on, `n > small_tokens`, `k % 32 = 0`, format in Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4, Q8_A | `quantize_q8` (activations to int8, one scale pair per 32 values, like llama.cpp's Q8_1) then `mul_mat_q8` (64-row × 128-token tiles, packed int8 dot products) |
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
* `/api/show` takes the `tools` and `thinking` capabilities from that Jinja
  template too (Ollama's renderer has both), so `think` is accepted.

### Gemma 4 E2B and E4B

`gemma4:e4b` (42 layers, 2560 wide, 8 query heads and 2 key/value heads,
sliding-window heads of 256 and global ones of 512, a 512-token window and a
global layer every sixth) adds two things to the larger Gemma 4 models,
after llama.cpp's `src/models/gemma4.cpp`:

* **Per-layer embeddings** (`engine/src/model/ple.rs`, `ple_mul.wgsl`):
  each layer gets an extra 256-wide input per token, the token's row of a
  per-layer table (`per_layer_token_embd`, 2.3 GB of Q6_K, read on the
  host from the memory-mapped file, never uploaded) plus a projection of the
  token's input embedding, both scaled by 1/√2. After the layer's
  feed-forward residual, `x += post_norm(proj · (gelu(inp_gate · x) ⊙ input))`.
  An image's or a sound's placeholders take the table's row 0 (the padding
  token), as in llama.cpp. Each device computes the inputs of its own layers
  (the first from its input rows, the others from a copy of the input
  embeddings the host writes).
* **Shared key/value caches**: the last 18 layers (24 to 41) have no cache:
  they compute queries only and attend over the cache of layer 22 (the last
  sliding-window layer before them) or 23 (the last global one). Ollama's
  file still carries their key and value projections, which are not loaded.
  When only the last row's logits are wanted, those layers run on that row
  alone, as llama.cpp prunes them. Layer placement keeps each of them on the
  device holding its source layer (a boundary among them moves back to layer
  22).

Images go through the `gemma4v` encoder (16 layers of 768) and sound
through the [audio encoder](#gemma-4-audio); unlike the larger sizes, their
image tokens are causal (llama.cpp treats them so for these two models). The
draft model is 256 wide; see
[speculative decoding](#speculative-decoding-with-gemma-4s-draft-model).

Accuracy (`engine/tests/gemma4_e4b.rs`, against llama.cpp on the CPU): the
same tokens from vkllm's tokenizer, and the greedy continuation of a
3,400-token prompt (past the window plus a batch, so the rings wrap) is
llama.cpp's for all 64 tokens, in one batch, in batches of 16 and one token
at a time, on one device and split over two. Speed on one Tesla P40: 36 tok/s
generating (tg128), 1,620 tok/s at pp512 (see
[Benchmarking](#benchmarking-and-profiling)).

### Gemma 3

Architecture `gemma3` (270M, 1B, 4B, 12B, 27B; 4B and up take images through
the vision projector beside the model, see
[Images through a vision projector](#gemma-3-images)), as in llama.cpp's
`gemma3.cpp`:

* five sliding-window layers per global one (layer l is global when
  `(l + 1) % 6 = 0`, or every n-th for a numeric `sliding_window_pattern`, or
  as listed by a boolean one), with [ring caches](#ring-kv-caches-gemma-3-and-4-inkling-2)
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
* See [recurrent state](#recurrent-state-nemotron-h-qwen-35-36-and-4) for what the Mamba2
  state means for prompt caching.

### Qwen 3.5 and 3.6 (Gated DeltaNet hybrid)

Architectures `qwen35` (dense: qwen3.5:0.8b to 27b, qwen3.6:27b) and
`qwen35moe` (mixture of experts: qwen3.5:35b, qwen3.6:35b), the
models of Ollama's `qwen3.5` and `qwen3.6` tags, written following
llama.cpp's `src/models/qwen35.cpp` and `qwen35moe.cpp` and checked against
Transformers' `qwen3_5` and `qwen3_5_moe` modelling code
(`engine/src/model/qwen35.rs`, with the token mixers it shares with Qwen 4
in `model/gdn.rs` and `model/gated_attn.rs`). Images go through the vision
projector Ollama keeps beside the model (see
[Qwen 3.5 and 3.6 with images](#images-through-a-vision-projector)), and the
multi-token prediction block of qwen3.6:27b and 35b can draft tokens (see
[multi-token prediction](#multi-token-prediction-qwen-35-and-36)). The
small tags' bundled draft model is not used.

* **Layers**: a pre-norm residual stack. Each layer RMS-norms its input
  (`attn_norm`), adds its token mixer's output to the residual, RMS-norms
  the sum (`post_attention_norm`) and adds its feed-forward output. The
  norm weights already hold `1 + w` in the GGUF; the gated norm's
  (`ssm_norm`) is used as it is. The last norm and the vocabulary
  projection are the usual `output_norm` and `output`.
* **Gated DeltaNet** (3 layers of 4: layer `l` unless `(l + 1) %
  full_attention_interval == 0`): the same kernels as
  [Qwen 4's](#qwen-4-hyper-connections-gated-deltanet-qsa-engram) (`attn_qkv`
  and `attn_gate`, or merged `attn_qkv_gate`; `ssm_beta` and `ssm_alpha`,
  or merged `ssm_beta_alpha`; `ssm_conv`, `gdn_prep`, `gdn_scan`), except
  that `gdn_norm` gates each normed head by `silu(z)` instead of
  `sigmoid(z)` (its `silu` parameter), as `Qwen3_5RMSNormGated` does. The
  shapes come from `ssm.conv_kernel` (4), `ssm.group_count` (query/key
  heads, 16), `ssm.time_step_rank` (value heads: 32 in qwen3.6:35b, 48 in
  qwen3.6:27b), `ssm.state_size` (head width, 128) and `ssm.inner_size`
  (the value width, checked). Value head h reads query/key head `h mod
  n_k`, as llama.cpp's converter lays them out. `ssm_out` adds the output
  to the residual directly (an accumulating matmul).
* **Gated attention** (every 4th layer), shared with Qwen 4 (without QSA):
  `attn_q` gives each head its query and an output gate, q and k get
  per-head RMS norms and NeoX rotary embedding on their first 64 of 256
  values (`rope.dimension_count`; the interleaved M-RoPE sections reduce to
  that for text, and [images](#images-through-a-vision-projector) give the tokens
  after them positions of their own), attention runs with the usual flash prefill, flash
  decode or chunked scores, and the output is multiplied by the sigmoid of
  the gate (`attn_gate`) before `attn_output` adds it to the residual.
* **Feed-forward**: `qwen35` has a SwiGLU MLP. `qwen35moe` routes each
  token to 8 of 256 SwiGLU experts (softmax over all experts, the best 8
  renormalised, as llama.cpp always does for this architecture; separate
  `ffn_gate_exps` and `ffn_up_exps`, or a fused `ffn_gate_up_exps`) and
  adds a SwiGLU shared expert (`ffn_*_shexp`, `expert_shared_feed_forward_length`
  wide) whose output `shexp_add` scales per token by
  `sigmoid(ffn_gate_inp_shexp · x)` while adding it to the residual.
* The tokenizer is Qwen's 248K vocabulary with the `qwen35` pre-tokenizer
  (letters with their combining marks). Generation stops at `<|im_end|>`
  or `<|endoftext|>` (`tokenizer.ggml.eos_token_ids`).
* Ollama renders the prompt in code: the tags name the `qwen3.5` renderer
  and parser (the qwen3.5 tags also carry a bare `{{ .Prompt }}` template,
  the qwen3.6 ones none). vkllm ports the renderer
  (`engine/src/prompt/qwen35.rs`) and uses it for those tags and for any
  `qwen35`/`qwen35moe` GGUF without a usable Go template (the GGUF's own
  Jinja template is not used, as in Ollama). With tools, the first turn is
  a system turn listing them (one Go-`json.Marshal`-style object per line,
  `<`, `>` and `&` escaped) with Qwen3-Coder XML tool-call instructions,
  followed by the leading system message; then one ChatML turn per
  message, content trimmed. Assistant turns after the last real user query
  carry `<think>\n{reasoning}\n</think>\n\n` before their content while
  thinking is on (earlier ones drop their reasoning), tool calls follow as
  `<tool_call>` XML, and consecutive tool results share one `user` turn of
  `<tool_response>` blocks. The prompt ends
  `<|im_start|>assistant\n<think>\n`, or with an empty closed think block
  for `think: false`; thinking is on by default. `<think>`, `<tool_call>`
  and their closing tags are ordinary (user-defined) tokens in this
  vocabulary, so the output is parsed as plain text: reasoning split at
  `</think>`, tool calls parsed as for Nemotron-H and Qwen 4. The server
  reports `tools` and `thinking` for the `qwen3.5` parser. A message's
  images become Ollama's `[img-N]` tags (see
  [images](#images-through-a-vision-projector)). Differences from Ollama:
  `developer` messages count as `system` ones, and tool-call arguments are
  listed in key order.
* The tags' parameters (`temperature` 1, `top_k` 20, `top_p` 0.95,
  `presence_penalty` 1.5) apply as for any model; with `--temperature 0`
  the presence penalty still applies, so a CLI run is not plain greedy.
* **Accuracy**: the kernels match CPU math on random data
  (`engine/tests/qwen4_kernels.rs`, including the SiLU-gated norm and
  `shexp_add`). On a 22-token and a 3344-token prompt (`engine/tests/qwen35.rs`
  against llama.cpp's CPU run on the same Ollama blobs), every model picks
  llama.cpp's best token, with logits at most 1.9 apart over a range of
  about 39 (mean 0.13 to 0.28) for qwen3.6:35b, 1.5 over 35 (mean 0.17 to
  0.21) for qwen3.6:27b and 1.1 over 38 (mean 0.13) for qwen3.5:0.8b.
  Batches of 16 and single tokens agree with one batch within 0.0011. The
  32-token greedy continuations equal llama.cpp's on both prompts for
  qwen3.6:35b and on the long one for qwen3.6:27b. The others part at a
  near-tie, where llama.cpp's two best tokens are within 0.06 (qwen3.5:0.8b,
  long prompt, after 4 tokens) or 0.017 (qwen3.6:27b, short prompt, after
  8 tokens) of each other; `VKLLM_TEST_GREEDY_MIN` lets the test accept
  that.
* **Speed** (Tesla P40s, `vkllm bench <model> --gpu 1,2`, which never
  drafts; in brackets without the
  [multi-token prediction head](#multi-token-prediction-qwen-35-and-36),
  `VKLLM_DRAFT=0`, which the 0.8b doesn't have. The 27b and the 0.8b fit on
  one card, where vkllm's placement keeps them, but the 27b's head and
  state snapshots spread it over both, which pipelines its prompts):

  | Model | Prompt (pp512) | Generation (tg128) | Load |
  |---|---|---|---|
  | qwen3.6:35b (`qwen35moe`, Q4_K_M) | 619 (632) tok/s | 38.4 (39.4) tok/s | 36 s |
  | qwen3.6:27b (`qwen35`, Q4_K_M) | 237 (187) tok/s | 9.8 (10.0) tok/s | 27 s |
  | qwen3.5:0.8b (`qwen35`, Q8_0) | 3267 tok/s | 139.6 tok/s | 4 s |

  Generation with drafting, as `run` and `serve` do by default: about 54
  tok/s (35b) and 15 tok/s (27b) on greedy code, 43 and 9.8 on sampled
  prose (see the measurements there).
* See [recurrent state](#recurrent-state-nemotron-h-qwen-35-36-and-4) for what the
  recurrent layers mean for prompt caching.

### Qwen 4 (hyper-connections, Gated DeltaNet, QSA, Engram)

Architecture `qwen4exp` (Ollama's `qwen4`, e.g. qwen4:35b-a3b), written
following llama.cpp's `src/models/qwen4exp.cpp` and checked against
Transformers' `qwen4_exp` modelling code (`engine/src/model/qwen4.rs`).
Images go through the vision projector beside the model (see
[Images through a vision projector](#qwen-35-36-and-4-images)); the multi-token
prediction block (`blk.{n_layer}`) is left on disk.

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
* See [recurrent state](#recurrent-state-nemotron-h-qwen-35-36-and-4) for what the
  recurrent layers mean for prompt caching.

### MiniCPM5

Ollama's openbmb/minicpm5 is MiniCPM5 1B (Q4_K_M, 688 MB), a plain `llama`
model: 24 layers, 16 query and 2 key/value heads 128 wide (wider than
`n_embd / n_head` = 96, from `attention.key_length`), RoPE base 5,000,000,
a 130,560-token `llama-bpe` vocabulary and an untied output matrix. It
ships no vision projector, audio encoder or draft head. (The 15B-A2.5B
mixture of experts, `minicpm5_moe` with its DSpark draft model, is not
supported.)

* **Prompt** (`engine/src/prompt.rs`): Ollama's template for it is ChatML
  without tools or thinking, but Ollama prefers a GGUF chat template that
  can do more than its own template (`shouldPreferChatTemplate`: more of
  tools, thinking and insert, by the same text checks; vkllm doesn't read
  Ollama's `OLLAMA_GO_TEMPLATE`, which overrides the choice) when the
  model's config names no renderer or parser, and
  then runs the model through llama.cpp's server, which renders the
  template and parses the output with a format it picks for the template.
  vkllm does the same where it has that parser: for MiniCPM5's template,
  recognised as llama.cpp does (the text `Tool usage guidelines:` with
  `<function name="` and `<param name="`; `prefers_gguf_template`). Other
  models Ollama switches this way (deepseek-r1:14b and 32b,
  llama3.2-vision:11b) keep their Ollama template in vkllm.
* **Thinking**: llama.cpp's server passes `enable_thinking` (true unless
  the request says otherwise) and Ollama asks thinking models to think
  when `think` is absent, so without `think` the prompt ends
  `<|im_start|>assistant\n<think>\n`; `think: false` ends it with an empty
  block, `<think>\n\n</think>\n\n`. Effort levels count as `true`.
* **Tools**: the template writes each tool with
  `tojson(ensure_ascii=False)`. vkllm's `tojson` (`engine/src/chat.rs`)
  writes what Python's `json.dumps` writes, as llama.cpp's template engine
  does: `", "` and `": "` separators, floats as Python prints them, and
  the arguments `ensure_ascii` (non-ASCII as `\uXXXX`; off unless given,
  as in `transformers` and llama.cpp),
  `indent`, `separators` and `sort_keys`, by position or name. Tools reach
  templates with their keys in the order of Ollama's `api.Tool` (`type`,
  `function` with `name`, `description`, `parameters`: `type`, `$defs`,
  `items`, `required`, `properties`; each property `anyOf`, `type`,
  `items`, `description`, `enum`, `properties`, `required`, then any other
  keys sorted). One difference remains: the properties themselves come in
  alphabetical order, where Ollama keeps the client's order. Tool results
  are sent back as `<|im_start|>user\n<tool_response>…</tool_response>`
  turns, assistant calls as the XML below.
* **Output** (`engine/src/output.rs`, `OutputFormat::MiniCpm5`): `<function`
  is a control token, so text is generated with special tokens visible.
  `<think>…</think>` is reasoning (keeping its last newline, as llama.cpp
  does). With tools in the request, text before the first `<function` is
  content, then come calls `<function name="NAME"><param
  name="ARG">value</param>…</function>`, one or more; a value in
  `<![CDATA[…]]>` may hold `<`, `&` or `</param>`. A parameter whose schema
  allows a string (llama.cpp's `may_be_string`: type `string`, a string
  `const` or `enum` value, an `anyOf`/`oneOf` branch or `$ref` that allows
  one) keeps its text as written, newlines included; any other is read as
  JSON. llama.cpp constrains the output with a grammar from `<function` on
  (only the request's tools and parameters, nothing after the calls);
  vkllm doesn't, and keeps what parses: an unknown parameter is JSON if it
  parses and text otherwise, text after the calls and a call that doesn't
  parse are content. Without tools, `<function…` is content.
* `/api/show` reports `completion`, `tools` and `thinking`, as Ollama does
  for it (no `insert`: that would need Ollama's template).
* **Checked** against llama.cpp (`engine/tests/minicpm5.rs`): the rendered
  prompts (thinking unset, on and off, tools with a tool round trip,
  non-ASCII tool descriptions) and parsed outputs (reasoning, content,
  string and JSON parameters, CDATA, two calls) equal llama.cpp's, and
  the tokenizer gives llama.cpp's ids for a 2,869-token prompt (a README
  excerpt, Chinese text, numbers, code and runs of spaces). On the GPU the
  logits after that prompt and after a 21-token one have llama.cpp's best
  token and differ from its CPU run by at most 3.2% of the logit range (0.4%
  on average), and greedy decoding gives llama.cpp's 32 tokens for both,
  with the 8-bit and the float prompt matmuls; no near-ties came up.
* **Speed** (Tesla P40, `vkllm bench openbmb/minicpm5 --gpu 1,2`, all 24
  layers on one card): 5,090 tokens/s prompt processing (pp512) and 150
  tokens/s generation (tg128); loading takes about 3 s.

### Inkling 2 Mini

Ollama's `inkling-2-mini` (`latest` is `26b-a5b-iq4_NL`) is a GGUF of arch
`inkling2_loop` (17.6 GB: the experts of layers 0–19 in IQ4_NL, those of
20–23 and the attention and convolution projections in Q8_0), a vision
projector (`clip`, projector type `inkling2v`, 0.64 GB BF16, see
[Inkling 2 images](#inkling-2-images)), a DSpark draft model (`dflash`,
750 MB BF16, see [speculative decoding with Inkling 2's draft
model](#speculative-decoding-with-inkling-2s-draft-model)) and the params
`draft_num_predict` 4. Robit's conversions (`robit/inkling-2-mini:q4-k-m`)
keep the experts in NVFP4 with a scale per expert; they load too. The code
is in `engine/src/model/inkling.rs`, after llama.cpp's
`src/models/inkling2.cpp` and `inkling2-loop.cpp`:

* **Layers**: 24, 2304 wide, 24 query and 8 key/value heads of 128. Layers
  6–17 (the loop core) run three times in a row, so a token makes 48 layer
  runs, each with its own KV cache and convolution history. Every pass over
  the core starts again from the prelude's output; in the later passes each
  core layer first mixes the previous pass's later block outputs and final
  stream (four learned queries) into messages for its Q, K, V and FFN
  inputs, blended in by a low-rank controller (`x − tanh(forget)·x +
  tanh(gain)·m`, both gates projected from the normed `[x | m]`).
* **Depth mixing** replaces the plain residual stream: layers come in
  blocks of 6, the first layer of a block starts a new stream (its
  attention output replaces the stream, which joins the list of finished
  block outputs), and every sub-block input, and the final output, is a
  softmax-weighted mix of the finished block outputs and the current
  stream, each RMS-normed, weighted by their dot products with a learned
  query. Between layers (and between devices) a token's state is the
  current stream plus up to four block outputs.
* **Attention** has no positional encoding. Queries are scaled per channel
  and capped to an L2 norm of 22.63 per head, keys capped the same way,
  values RMS-normed. Each query head also projects 16 relative-position
  features whose product with a learned table gives a bias per distance (0
  past 1024), and a sink logit per token and head joins the softmax's
  denominator; the output is gated by a sigmoid. Five layers of six attend
  over a 1024-position sliding window ([ring caches](#ring-kv-caches-gemma-3-and-4-inkling-2));
  the sixth (layers 5, 11, 17, 23) attends over everything, with its own Q,
  K and V inputs, and from position 8191 on scales queries and relative
  features by `1 + 0.1·ln((pos + 1) / 8192)`.
* **Short convolutions** (4 causal taps plus the input, then a fixed
  rescale) follow the key and value projections (the full-attention layers
  add per-token taps projected from the input) and both sub-blocks'
  outputs. Their inputs from earlier positions live in a ring of 64
  positions per layer run.
* **Experts**: 8 of 128, picked by sigmoid weight plus a selection bias,
  renormalised and scaled by 8, with the SITU activation (β 4, linear β 25)
  on fused gate/up rows. Output softcap 30; the 201,024-row output matrix
  is cut to the 200,058-token vocabulary.
* **Placement**: the loop core must sit on one device (a device boundary
  that would fall inside it moves to its nearer end); with the draft model
  the whole model must (the draft reads states from inside the core and
  after the last layer), so [automatic placement](#automatic-placement) puts
  the model and its draft on one device ([legacy](#legacy-placement): on the
  last device, when it fits there), see
  [its draft model](#speculative-decoding-with-inkling-2s-draft-model).
  On a 24 GB Tesla P40 the model takes 17.1 GB of weights, so one card
  holds it.
* **Rewinding**: the sliding-window rings reach back `n_batch` positions and
  the convolution rings 61 (64 minus 3 taps), so a prompt that diverges
  from the cache more than 61 tokens before its end is recomputed from
  position 0, and no snapshots are kept. Chat turns usually diverge where
  the client drops the earlier turn's reasoning, so each turn re-reads the
  conversation. Rejected drafts are always within reach.
* **Prompt** (`engine/src/prompt/inkling2.rs`): a port of Ollama's built-in
  `inkling2` renderer, which the tag names. Each message is a run of frames
  `{role}{content kind}{body}<|end_message|>` (`<|message_user|>`,
  `<|message_system|>`, `<|message_model|>`, `<|message_tool|>{name}`;
  `<|content_text|>`, `<|content_thinking|>` for an assistant's reasoning,
  `<|content_image|>`). Tools come first as
  `<|message_system|>tool_declare<|content_xml|>{specs}<|end_message|>`
  (compact JSON, sorted keys). Before the first non-system message comes
  `Thinking effort level: {effort}` as a system frame: `think` false or
  `none` → 0, `minimal` 0.1, `low` 0.2, `medium` 0.7, true, unset or `high`
  0.9, `xhigh` and `max` 0.99. An assistant's tool calls follow its text
  as `<|message_model|>{name}<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>`,
  and every assistant message ends with `<|content_model_end_sampling|>`.
  Differences from Ollama: vkllm's messages carry no tool-call ids, so a
  tool result without a name stays unnamed (Ollama looks the name up from
  the call with the result's id), and argument values keep their keys
  sorted at every level (Ollama sorts the top level only).
* **Output** (`engine/src/output.rs`, `OutputFormat::Inkling2`): a port of
  Ollama's `inkling2` parser over the output with special tokens shown:
  `<|content_thinking|>` bodies are reasoning (dropped when thinking is
  off), `<|content_invoke_tool_json|>` bodies tool calls (their name must
  match the frame header's, if it has one), `<|content_tool_error|>`
  bodies are dropped, and text frames, raw tool text and text outside any
  frame are the answer. Differences: a call that doesn't parse, or names
  another tool than its header, is shown as text instead of failing the
  request.
* **Tokenizer**: the GPT-4o split regex with the GGUF's `ignore_merges`
  (pre-tokenizer `inkling2`), no BOS.
* **Checked** against llama.cpp on the CPU (`engine/tests/inkling.rs`): the
  tokenizer gives llama.cpp's ids for a 32-token chat prompt and a
  2,341-token one (past the window); the logits after them have llama.cpp's
  best token, within a tenth of the logit range for the short prompt (a
  fifth for the long one: over 2,341 tokens and 48 layer runs of 8-of-128
  routing, near-ties in the routing flip with any change of rounding;
  llama.cpp's own logits move by 1.7 of a range of 51 between batches of 64
  and 512, vkllm's float path lands 2.1 from them and its 8-bit path 8.7),
  and greedy decoding gives llama.cpp's 32 tokens for both, with the 8-bit
  and the float prompt matmuls. One batch, batches of 16, single tokens and
  a rewind within the convolutions' reach agree. The kernels are checked
  against CPU math (`engine/tests/inkling_kernels.rs`).
* **On an AMD card**: an 8 GB Radeon RX 590 (Mesa's RADV driver) runs the
  model alone, with its [experts streamed](#experts-streamed-from-disk), and
  was compared with a Tesla P40 along the P40's greedy text (three prompts of
  35, 40 and 2,102 tokens, 96 tokens each, float matmuls). The logits are 0.04
  apart on average, over a range of 50, and the best token is the same at 286
  of the 288 positions; at the other two the P40's best two tokens are within
  0.04 of each other. Before the KV cache was [rounded to the nearest
  f16](#memory-weights-kv-cache-and-scratch-buffers) on AMD cards, they were
  0.16 apart, with another best token at 5 positions. What is left comes from
  near-ties in the routing: in each of three prompts, the first expert the two
  cards disagree on is a token's 8th of 128, 1 to 4 millionths ahead of the
  9th. Up to there their router logits differ by 0.00004 (median), no more
  than the P40's do from those of llvmpipe, Mesa's CPU driver. So a long
  greedy text can still part from the P40's at some point, as the P40's own
  does between the 8-bit and the float matmuls. Two runs on the RX 590 give
  the same bits.
* **Speed** (Tesla P40, `vkllm bench inkling-2-mini --gpu 1,2`, the whole
  model and its draft on one card): 308 tokens/s prompt processing (pp512)
  and 20.5 tokens/s generation (tg128); loading takes about 30 s with the
  file in the page cache (70 s from disk). Each token runs 48 layers' worth
  of 8-of-128 experts, so generation reads about 1.9 GB of expert weights
  per token. Before IQ4_NL's levels moved to a table in workgroup memory
  (see [matrix-vector kernels](#matrix-vector-kernels-and-rows-per-subgroup)),
  generation ran at 18.5 tokens/s. The RX 590 above holds a third of the
  experts (5.1 of 15.8 GB) and fetches the others from system memory over a
  PCIe x1 link: 0.8 tokens/s, and 5.9 tokens/s for a prompt of 2,100
  tokens.

### Amazon Ergo

`ergo`: 64 layers of 8,192 wide hidden states, the first dense and the rest
with 256 experts (8 per token) and a shared one, a vocabulary of 262,144 and
about 1.1 trillion weights. It needs its [experts streamed from
disk](#experts-streamed-from-disk) on anything but a very large machine. Text
only, like the model itself. The graph follows llama.cpp's
(`engine/src/model/ergo.rs`):

* **Norms**: every sub-block's input and output are RMS-normed, and each
  residual is scaled per channel. The norms have no epsilon to speak of
  (1e-12).
* **Attention**: 64 heads of 128 with 8 key/value heads, queries and keys
  RMS-normed per head. Three layers of four look back 512 tokens, with RoPE;
  every fourth sees the whole context and has no positional encoding.
* **Feed-forward**: `down(relu(up(x))²)`, no gate. An expert is 4,096 wide,
  the shared one 8,192, the dense layer 32,768.
* **Routing**: sigmoid weights; the 8 best after adding a bias per expert,
  whose own weights are then divided by their sum and scaled by √8. Each
  expert's output goes through an RMS norm with weights of its own before it is
  added.

Two conversions exist, and both load: llama.cpp's, and antirez's
(`antirez/ergo-gguf`), which names some tensors differently, fuses the query,
key and value matrices, and keeps the original model's residual gates where
llama.cpp's has the two scales each stands for (`normalize` turns them into
those). `antirez/ergo-gguf`'s `Ergo-IQ2_XXS-Q2_K.gguf` (368 GB) is the one the
speeds here are measured with: experts IQ2_XXS and Q2_K, the core BF16 (kept
as 8-bit unless `--stream-core file` is given), the token embedding F32 (8.6 GB, never
loaded: its rows are read as they are needed).

**Prompts** are rendered by `engine/src/prompt/ergo.rs`, with Amazon's
default system prompt when there is none. Thinking is on unless `--think
false` (or the API's `think: false`); tools are offered and called in the
model's own format, and `engine/src/output.rs` separates the reasoning, the
answer and the tool calls.

**The tokenizer** (`engine/src/tokenizer.rs`) is a byte-fallback BPE over
whole lines of text with `▁` for spaces, and splits text as the model's own
`tokenizer.json` does.

The `ergo` test makes a tiny random model in both conversions and checks its
logits against a CPU reference written out in the test, with the experts in
VRAM and streamed, and with the core as in the file and as 8-bit. llama.cpp
gives the same logits for that model to within 0.1% of their range.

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
  at 6404 tokens, times `VKLLM_CROSS_IMAGES`, below). Tokens before the first
  image token, and every token of a prompt without an image, pass through
  these layers unchanged, as in Meta's code. Prompts use flash prefill and
  flash decode with the image's tokens as keys (no causal mask).
* **Several images** follow Meta's `create_vision_mask` (transformers'
  `get_cross_attention_token_mask`): the tokens from an image token up to the
  next one see that image; image tokens in a row form a group, and the text
  after the group's last one sees all of its images at once (each image
  token itself sees the group's images up to its own); the last image (or
  group) is seen to the end. The cross-attention caches hold one group, its
  images one after another, so a token's images are always the caches'
  first `len` slots (`cross.rs`'s `Seen`); an evaluation is cut before each
  image token that starts a new group (`Model::cross_parts`), and a group
  that isn't in the caches yet is encoded (or re-encoded) when its first
  tokens are evaluated. The caches hold `VKLLM_CROSS_IMAGES` images' worth
  (2 by default), so that many may come in a row; more is an error. Images
  in a row are one set of keys to the text, with nothing that tells their
  order: asked about "the first" and "the second" of two pictures sent
  together, the 11b model describes the same one first either way. (Meta
  trained it on one image at a time.)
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
* **Prompts**: each message with images gets one `<|image|>` per image
  before its text (unless the text has as many already), and the images go
  to the model in the order of their tags, every message's (Ollama, which
  no longer runs this model, kept only the latest message's image). So two
  images in one message are seen together by its text, and an image in a
  later message replaces the earlier ones for the text after it.
  `/api/generate` takes `images` the same way (the tags go before the
  prompt). A prompt with more image tokens than images is an error.
  `/api/show` and loaded models report the `vision` capability.

### Images through a vision projector

Ollama keeps the image encoder of most vision models beside the model: a
layer of type `application/vnd.ollama.image.projector`, a GGUF of
architecture `clip` whose `clip.projector_type` (or
`clip.vision.projector_type`) names the encoder. vkllm runs these, following
llama.cpp's `mtmd` library (which Ollama now runs, at tag b13269), with
Transformers' models where llama.cpp's code is unclear:

| family | text arch | projector type | encoder | tokens per image | code |
|---|---|---|---|---|---|
| Qwen 3.5 and 3.6, Qwen 4 | `qwen35`, `qwen35moe`, `qwen4exp` | `qwen3vl_merger` | ViT, 2×2 merger | 8 to 4096 (a 500×375 photo: 192) | `qwen_vision.rs` |
| Gemma 3 | `gemma3` | `gemma3` | SigLIP, 4×4 pooling | 256 | `gemma_vision.rs` |
| Gemma 4 26B and 31B | `gemma4` | `gemma4v` | SigLIP with 2-D RoPE, 3×3 pooling | 70 to 280 (a 500×375 photo: 80) | `gemma_vision.rs` |
| Gemma 4 12B | `gemma4` | `gemma4uv` | patch embedding only | 70 to 280 | `gemma_vision.rs` |
| Gemma 4 E2B and E4B | `gemma4` | `gemma4v` (and `gemma4a` audio) | SigLIP with 2-D RoPE, 3×3 pooling, clamped linears | 70 to 280 | `gemma_vision.rs`, `gemma_audio.rs` |
| LLaVA (1.5-style) | `llama` | `mlp` | CLIP ViT-L/14, two-layer MLP | 576 | `clip_vision.rs` |

`run` and `serve` load the projector with the model unless `VKLLM_VISION=0`
(`LoadOptions::projector`); a model loaded without one (a bare GGUF path, a
tag without the layer, or `VKLLM_VISION=0`) refuses requests with images,
and `/api/show` reports the `vision` capability only when the projector is
there and of a type above (and the `audio` capability when the projector
also holds Gemma 4's audio encoder). Other projector types (LLaVA 1.6's tiled
`image_grid_pinpoints`, MiniCPM-V's resampler, gemma4:12b's encoder-free
audio `gemma4ua`) are not loaded. Where images sit in the prompt is `engine/src/model/images.rs`.

* **Prompts**: a template model (Gemma 3, LLaVA) writes each image as an
  `[img-N]` tag, numbering the conversation's images from 0, before its
  message's text with no space (or in place of an `[img]` in the text), as
  Ollama's template path does; a model with a renderer (Qwen, Gemma 4) puts
  the tags before the text followed by a space, as Ollama's renderers do.
  vkllm replaces each image's first tag with the family's wrap tokens around
  one placeholder per image token: `<|vision_start|>` … `<|vision_end|>`
  (Qwen), `<start_of_image>` … `<end_of_image>` (Gemma 3), `<|image>` …
  `<image|>` (Gemma 4), none (LLaVA). Where a placeholder goes into the
  model, its row of the image's embeddings takes the place of a token
  embedding (unscaled, also where the text embeddings are scaled). A
  message may carry any number of images, and so may a conversation; an
  image without its tag in the rendered prompt (a request's own `template`,
  or `raw`) is an error. `/api/chat` takes each message's `images`,
  `/api/generate` its `images`, `/v1/chat/completions` `image_url` parts with
  `data:` URLs, and `vkllm run` one `--image`, sent with the first message.
* **Attention within an image**: Gemma's image tokens attend to each other
  both ways (llama.cpp's non-causal image decode; all Gemma 3 and the Gemma 4
  sizes above except E2B and E4B, whose image tokens are causal): each image's placeholders run as a batch of their own, in
  which every query sees the whole batch (the attention kernels' `bidir`
  mode, still within a sliding window). An image's tokens must then fit one
  batch (`--batch`, 512 by default, holds every image above), and a cached
  prefix is only reused up to the start of an image it would cut. Qwen's and
  LLaVA's image tokens are causal like text.
* **Caching**: images are told apart by a hash of their bytes, and an
  image's embeddings are kept while requests keep sending it, so the images
  of a chat, sent again with every turn, are encoded once. A cached prefix
  counts past an image only if the request has the same image in the same
  place (saved snapshots remember their images). A prompt whose images don't
  fit the context is an error, since cutting it would split an image, and
  generation stops (`length`) when it fills a context holding an image
  instead of shifting it, as llama.cpp's server does.
* **Memory**: the encoder runs on the device with the output matrix, its
  weights in the projector's format (0.2 GB for gemma4:12b, 0.6 GB for
  llava:13b, 0.85 GB for gemma3:4b, about 0.9 GB for Qwen, 1.0 GB for
  gemma4:e4b, of which 0.6 GB is the audio encoder, and 1.2 GB for
  gemma4:26b and 31b) plus the activations of the largest image, counted
  when layers are placed. `VKLLM_VERBOSE` prints each image's token grid and
  encoder time.
* **Accuracy** (`engine/tests/vision.rs`, against llama.cpp's `mtmd` run on
  the CPU with the projector converted to F32: with BF16 weights its CPU
  backend rounds activations to BF16, which alone moves its embeddings by
  about 1%). Embeddings are compared row by row (relative error), then the
  logits after a chat prompt holding the picture and the 24-token greedy
  description:

  | model | picture (tokens) | embeddings worst / mean | logits max / mean over range | greedy |
  |---|---|---|---|---|
  | qwen3.6:35b | 500×375 (192) | 0.72% / 0.11% | 1.08 / 0.14 over 31.7 | 24 of 24 |
  | qwen3.6:27b | 500×375 (192) | 0.28% / 0.05% | 3.52 / 0.33 over 34.0 | 10 of 24¹ |
  | qwen3.5:0.8b | 500×375 (192) | 0.80% / 0.10% | 0.67 / 0.11 over 31.5 | 24 of 24 |
  | qwen4:35b-a3b | 500×375 (192) | 1.17% / 0.09% | 5.10 / 0.80 over 34.8 | 2 of 24² |
  | qwen4:35b-a3b | 1920×1088 (2040) | 2.39% / 0.17% | 6.25 / 0.90 over 34.6 | 2 of 24² |
  | gemma3:4b | 500×375 (256) | 0.54% / 0.08% | 5.22 / 0.85 over 123.2 | 24 of 24 |
  | gemma4:12b | 500×375 (80) | 0.00% / 0.00% | 2.92 / 0.74 over 55.5 | 24 of 24 |
  | gemma4:12b | 1920×1088 (264) | 0.00% / 0.00% | 3.38 / 0.42 over 55.3 | 24 of 24 |
  | gemma4:26b | 500×375 (80) | 2.72% / 0.25% | 4.51 / 1.30 over 52.9³ | 8 of 24⁴ |
  | gemma4:31b | 500×375 (80) | 2.82% / 0.25% | 4.16 / 0.58 over 50.9 | 24 of 24 |
  | gemma4:e4b | 500×375 (80) | 0.20% / 0.07% | 1.13 / 0.17 over 51.5 | 23 of 24⁵ |
  | llava:13b | 500×375 (576) | 4.43% / 0.18% | 0.17 / 0.03 over 32.5 | 24 of 24 |

  1. qwen3.6:27b's follows llama.cpp's for 10 tokens, then writes " moons"
     where llama.cpp writes " the": three tokens lie within 0.17 of each
     other there (20.97, 20.85, 20.80), well inside the two runs' rounding.
     Its logits are touchy: the merger's exact GELU instead of the tanh form
     (a 0.1% change of the embeddings) brings the largest difference down to
     2.66.
  2. Qwen 4 amplifies rounding (its text alone is a tenth of the logit range
     from llama.cpp's, as far as vkllm's own 8-bit and float paths are from
     each other). After "This image" llama.cpp's greedy run writes
     " displays" (" captures" for the second picture) where vkllm writes
     " is" (" shows"); given "This image" as part of the prompt, llama.cpp
     itself picks " is" (18.76, against 18.61 and 17.81 for " displays"), so
     its own runs part there.
  3. Mostly a shift common to every logit, which doesn't change any
     probability: 3.21 and 0.39 once it is taken out.
  4. After "This image displays a", llama.cpp's two best tokens lie 0.04
     apart (" series" 23.68, " comparison" 23.65); vkllm writes the second.
  5. The last token, where llama.cpp's own best two lie close together.

#### Qwen 3.5, 3.6 and 4 images

After llama.cpp's `tools/mtmd/models/qwen3vl.cpp`, `mtmd-image.cpp` and
`mtmd.cpp` and Transformers' `Qwen3_5VisionModel`. Qwen 4's projector has
the same shapes and tensor names as qwen3.6:35b's (other weights).

* **Preprocessing** (llama.cpp's `mtmd-image.cpp`, after Transformers'
  `smart_resize`): the image (PNG, JPEG or WebP; transparency dropped, as
  llama.cpp's decoders do) is resized without padding to sides that are
  multiples of 32, near its own size and aspect ratio, with between 8 and
  4096 merged tokens of 32×32 pixels (`clip.vision.image_min_pixels` and
  `image_max_pixels` in pixels change those). A bigger image is shrunk to
  fit, so one image takes at most 4096 tokens of context (a 500×375 photo
  becomes 512×384, 16×12 = 192 tokens). The resize is Pillow's bicubic
  filter, as llama.cpp ports it. Pixels are normalised with mean and
  deviation 0.5 and cut into 16×16 patches.
* **Encoder** (27 layers 1152 wide in qwen3.6:27b and 35b and qwen4:35b-a3b,
  12 layers 768 wide in qwen3.5:0.8b): each patch through the patch
  embedding (the file splits its kernel over Qwen-VL's two video frames,
  which a still image sums), plus the learned 48×48 position embedding
  resized to the patch grid; then pre-norm layers with attention over all of
  the image's patches (a 2-D rotary embedding by patch row and column) and a
  tanh-GELU MLP. The merger LayerNorms the states, puts each 2×2 window's
  four side by side and maps them through a GELU MLP to the text model's
  width: one embedding per merged token. The GELU is llama.cpp's tanh form;
  Transformers' merger uses the exact one, which moves Qwen 4's embeddings
  by about 1% (a constant offset), Qwen 3.6's by 0.1%. Projectors with deepstack
  layers (Qwen3-VL's own models) are refused.
* **Positions** (multi-axis rotary positions, M-RoPE): a text token has the
  same position on every axis. An image starting at position p gives its
  token i of a grid nx tokens wide the positions (p, p + i / nx, p + i mod
  nx) on the time, height and width axes (the `rope.dimension_sections` 11,
  11 and 10 of the 32 rotated pairs, interleaved), and the text after it
  goes on at p + max(nx, ny), not p + nx · ny. So past an image a token's
  position is no longer its cache slot: the gated-attention layers of every
  batch that holds or follows an image run `qk_rope_store_mrope`, which
  reads each token's positions from a buffer (other batches run the usual
  kernel). The cache, the causal mask and the Gated DeltaNet layers go by
  slot, as in llama.cpp.
* **Qwen 4**: the same positions also turn the QSA indexer's queries and the
  pooled block keys (each block by its first member's position;
  `qsa_pool_mrope`), and every image position hashes into the Engram table
  as `<|image_pad|>` (`ple.image_token_id`), as llama.cpp's
  `llm_graph_input_qwen4exp_ple` does.
* **Caching**: the prompt cache is reused as for any
  [recurrent model](#recurrent-state-nemotron-h-qwen-35-36-and-4) (only a
  prompt that continues the whole cache).
* **Speed** (Tesla P40): a 500×375 photo takes 61 ms in qwen3.6:35b's
  encoder; a 1920×1088 one (8160 patches, 2040 tokens) about 5 s, most of
  it attention over all patches.

#### Gemma 3 images

After llama.cpp's `tools/mtmd/models/siglip.cpp` (`build_siglip` for
`PROJECTOR_TYPE_GEMMA3`) and Transformers' `Gemma3MultiModalProjector`.

* **Preprocessing**: the image is fitted into 896×896 without distortion
  (Pillow's bilinear filter, as llama.cpp ports it; the longer side to 896,
  the other rounded up), centred on black and normalised with mean and
  deviation 0.5: 64×64 patches of 14×14 pixels.
* **Encoder**: SigLIP (27 layers 1152 wide in gemma3:4b, 16 heads of 72):
  the patch embedding (its 588-value rows padded to 592, since the float
  matrix kernels read rows in blocks of 8) with its bias plus the learned
  position embedding, then pre-norm layers (LayerNorm with bias, attention
  with q/k/v biases over all 4096 patches, a tanh-GELU MLP; the file stores
  the MLP's two matrices under each other's names, told apart by shape) and
  a final LayerNorm. The projector averages each 4×4 window of patches
  (16×16 = 256 tokens), RMS-normalises them with `mm.soft_emb_norm` and maps
  them to the text model's width (`mm.input_projection`, stored transposed).
* **Tokenizer of Ollama's file**: gemma3:4b's GGUF doesn't say
  `tokenizer.ggml.add_space_prefix = false`, and marks `<start_of_image>` and
  `<end_of_image>` as normal tokens, so llama.cpp (and Ollama with it) puts a
  `▁` after every special token and writes the image markers as text. vkllm
  keeps the tokens the model was trained with (one id per marker, no extra
  spaces), as a llama.cpp conversion of the model does; the reference above
  ran llama.cpp on a copy of the file with that metadata set.
* **Speed**: the 4096-patch encoder takes about 1.7 s per image on a Tesla
  P40.

#### Gemma 4 images

After llama.cpp's `tools/mtmd/models/gemma4v.cpp` and `gemma4uv.cpp`.

* **Preprocessing**: the image is resized without padding (Pillow's bicubic
  filter) to a size near its own, both sides multiples of 48 (16-pixel
  patches, 3×3 pooled), with 70 to 280 tokens (llama.cpp's
  `calc_size_preserved_ratio`): a 500×375 photo becomes 480×384, 10×8 = 80
  tokens. Pixels are scaled to 0…1 (`gemma4uv`) or −1…1 (`gemma4v`).
* **`gemma4v` (26B, 31B)**: SigLIP layers (27 of 1152, 16 heads of 72) with
  RMS norms, q/k norms and a weightless norm on the values, a 2-D rotary
  embedding (NeoX pairs, the first half of each head by patch column, the
  second by row, base 100), attention scale 1, a GELU-gated MLP and
  post-attention and post-MLP norms; the patch embedding has no bias, and
  the learned positions are two tables, by column and by row. The pooler
  averages each 3×3 window, scales by √1152, subtracts `std_bias` and
  multiplies by `std_scale`, RMS-normalises and projects.
* **E2B and E4B** use `gemma4v` too (16 layers of 768, 12 heads of 64), with
  every linear of the layers clamped: each has `input_min`/`input_max` and
  `output_min`/`output_max` scalars, and its input and output are clipped
  to them, as llama.cpp's `clamp_info_map` does.
* **`gemma4uv` (12B)**: no transformer layers: each 48×48-pixel patch
  (channel, then row, then column) is LayerNormed, embedded, LayerNormed,
  given its column and row embeddings, LayerNormed again, RMS-normalised and
  projected to the text model's width; the text model does the rest.
* **Speed** (Tesla P40): a 500×375 photo takes 31 ms in gemma4:12b's encoder
  (a 1920×1088 one, 264 tokens, 126 ms), 0.10 s in E4B's and 0.23 s in 26B's
  and 31B's.

#### LLaVA images

After llama.cpp's `tools/mtmd/models/llava.cpp` (`PROJECTOR_TYPE_MLP`).

* **Preprocessing**: the image is fitted into 336×336 (Pillow's bicubic
  filter) and centred on CLIP's mean colour (122, 116, 104), normalised with
  CLIP's mean and deviation: 24×24 patches of 14×14 pixels.
* **Encoder**: CLIP ViT-L/14: the patch embedding, a class token and the
  learned positions, a LayerNorm, then pre-norm layers (16 heads of 64,
  quick-GELU MLP, with biases; 22 of the 23 layers the file holds, as
  llama.cpp runs them) and no final norm; the two-layer MLP projector (GELU
  between) maps 576 of the 577 states to the text model's width. Which ones
  follows llama.cpp, whose current code differs from Transformers'
  `LlavaForConditionalGeneration` (and from llama.cpp's own older
  `clip.cpp`): the class token goes after the patches, so patch i takes
  position embedding i (Transformers: i + 1) and the class token the last,
  and the first state is dropped, so the text model gets patches 1 to 575
  and the class token (Transformers: all 576 patches).
* **Speed**: 151 ms per image on a Tesla P40.

#### Inkling 2 images

The projector (`engine/src/inkling_vision.rs`, after llama.cpp's
`tools/mtmd/models/inkling2v.cpp`) is a 23-layer vision transformer with a
class token, learned position embeddings and 2-D rotary embeddings, then a
2×2 merge to the text model's width:

* **Preprocessing**: an image keeps its size unless, with both sides
  rounded up to multiples of 40 (a 20-pixel patch times the 2×2 merge), it
  holds more than 1024 merged tokens; then it is resized keeping its aspect
  ratio (Pillow's bicubic filter) to sides that are multiples of 40 within
  that. Its sides are then padded to multiples of 40 at the right and
  bottom, pixels scaled to −1…1 (the padding a raw −1 put through the same
  scaling, as llama.cpp does), and cut into 20×20 patches. A 500×375 photo
  becomes 130 tokens, a 2000×1125 one 1008.
* **Encoder**: the patch embedding (a 20×20 stride-20 convolution without
  bias) plus the learned 32×32 position embedding resized to the patch
  grid (bilinear, half-pixel centres); a class row goes first and every
  row through a LayerNorm. Each layer: LayerNorm, attention over every row
  (q, k, v with bias, rotary angles from the row's column for the first
  quarter of each head's pairs and its row for the rest), output projection
  times the layer scale, residual; LayerNorm, an MLP with exact GELU times
  its layer scale, residual.
* **Projector**: the class row is dropped and each 2×2 window's four patch
  states go side by side through `mm.1`, GELU and `mm.2`. The patches run
  in merge order from the start (a row's place comes from its position
  embedding and rotary angles), so the merge needs no shuffle.
* **Prompt**: an image is its run of embeddings inside the renderer's
  `<|message_user|><|content_image|>…<|end_message|>` frame, as the model's
  own template lays it out (with its `<|unused_200054|>` placeholder
  expanded) and Ollama's runner does.
* **Checked** with a 2000×1125 photo (`engine/tests/vision.rs`): the
  embeddings are within 0.7% of llama.cpp's (worst row; the reference made
  with the projector converted to F32), and the greedy answer about the
  image matches llama.cpp's for 25 tokens, up to a near-tie 0.03 apart in
  llama.cpp's own logits (26.49 against 26.46).
* **Speed** (Tesla P40): the encoder takes 0.11 s for a 500×375 image (130
  tokens) and 1.27 s for a 2000×1125 one (1008 tokens); with its 1,034-token
  prompt, the latter's answer starts after 5.6 s.

### Gemma 4 audio

Gemma 4 E2B and E4B take speech: their projector (`clip.has_audio_encoder`,
`clip.audio.projector_type` `gemma4a`) holds a conformer audio encoder beside
the image encoder. vkllm runs it as llama.cpp's `mtmd` does (code in
`engine/src/gemma_audio.rs`, `audio_attn.wgsl`, `glu_dwconv.wgsl`):

* **Input**: as in Ollama, sound files come in `images` (`/api/chat`
  messages, `/api/generate`) and are told apart by their first bytes:
  `RIFF…WAVE`, `ID3` or an MP3 frame sync, and `fLaC`. The OpenAI API takes
  `input_audio` parts (base64 `data`); `vkllm run` takes `--audio` (an alias
  of `--image`). Models without the audio encoder refuse sound files.
* **Decoding**, as llama.cpp's `mtmd-helper.cpp` (miniaudio) does by
  default: WAV (8, 16, 24 and 32-bit integer, 32 and 64-bit float, also
  `WAVE_FORMAT_EXTENSIBLE`) by hand, MP3 with `nanomp3` (a pure-Rust port of
  minimp3, which miniaudio's dr_mp3 descends from; the encoder delay is
  trimmed the same way) and FLAC with `claxon`; channels are averaged to mono
  and other rates resampled to 16 kHz with a port of miniaudio's linear
  resampler (linear interpolation after, or before, a 4th-order Butterworth
  low-pass at half the lower rate), as many samples as llama.cpp asks
  miniaudio for (`ma_calculate_frame_count_after_resampling`). The samples
  equal llama.cpp's exactly at 16 kHz and to within 2.4e-7 from 44.1 and 48
  kHz WAV and FLAC; MP3 within 2.3e-5 (under one 16-bit step: nanomp3 and
  dr_mp3 round differently).
* **Features** (`mtmd-audio.cpp`'s Gemma 4 preprocessor): the audio is cut
  into 30-second segments, each encoded on its own. A segment is padded with
  160 zeros in front and framed with a 320-sample periodic Hann window, hop
  160, zero-padded to a 512-point FFT; the magnitude spectrum goes through
  128 HTK mel filters (0 to 8 kHz, unnormalised), floored at 0.001 and
  logged.
* **Subsampling**: two 3×3 convolutions with stride 2 in time and frequency
  (128 and 32 channels; LayerNorm over channels and ReLU after each; run on
  the host, threaded), flattened and projected to 1024: 4 frames per token,
  so a second of audio is 25 tokens (a 30-second segment 750).
* **Conformer** (12 blocks, 1024 wide, 8 heads of 128): each block is half a
  feed-forward step (pre and post RMS norms, SiLU), attention, a convolution
  module and another half feed-forward step, then an RMS norm. Attention is
  local and causal: each token sees itself and the 11 before it (the
  `audio_attn` kernel). Queries are scaled per dimension
  (`per_dim_scale`·1/√128/ln 2), keys by ln(1+e)/ln 2, and each score gets a
  relative-position term, q · (W_rel · sinusoid(distance)); scores are
  soft-capped at 50. The convolution module is an RMS norm, a pointwise
  1024 → 2048 linear, a GLU, a causal depthwise convolution of width 5
  (`glu_dwconv` does both), an RMS norm, SiLU and a pointwise 1024 → 1024
  linear; the norm before the pointwise linear is the GGUF's `conv_norm`, the
  one after the convolution `norm_conv`, as llama.cpp reads them. Every
  linear has input and output clamps like E4B's image encoder.
* **Output**: a 1024 → 1536 linear with bias, a weightless RMS norm and the
  1536 → 2560 projection into the text model. Each sound file becomes one
  run of placeholders between `<|audio>` and `<audio|>` (its segments one
  after another), and its tokens are causal in the text model.
* **Memory and speed**: 0.6 GB of weights (BF16) on the device with the
  output matrix, plus activations for one segment (about 50 MB). A
  30-second segment takes about 0.22 s on a Tesla P40 (1.5 s of audio: 65
  ms).
* **Accuracy** (`engine/tests/audio.rs`, against llama.cpp's `mtmd` on the
  CPU with the projector converted to F32):

  | clip | tokens | embeddings worst / mean | logits max / mean over range | greedy |
  |---|---|---|---|---|
  | 29.4 s speech, 16 kHz WAV | 736 | 0.76% / 0.03% | 2.05 / 0.25 over 56.5 | 64 of 64 |
  | 1.5 s speech, 48 kHz WAV | 37 | 0.03% / 0.02% | 1.99 / 0.16 over 58.0 | 3 of 3 |
  | the 29.4 s clip twice (2 segments) | 1472 | 4.59%¹ / 0.04% | 2.48 / 0.30 over 55.6 | 24 of 24 |
  | the 29.4 s clip as 44.1 kHz stereo FLAC | 736 | 4.49%¹ / 0.04% | 2.22 / 0.26 over 57.0 | 8 of 8 |
  | llama.cpp's `test-2.mp3` (17.4 s, speech) | 436 | 4.73%¹ / 0.14% | 1.88 / 0.27 over 53.5 | 24 of 24 |

  1. One or two rows; the rest are within 2.6% (MP3) and 0.8% (the
     others). Those rows are that touchy in the model itself: noise of
     1e-7 added to the FLAC clip's samples moves its worst row by 19% in
     vkllm's own encoder. The test asks for a mean within 1% and at most
     one row in a hundred over 5%.

  Transcribing the 29.4 s clip, vkllm and llama.cpp write the same 64
  tokens; the MP3 (a reading about a 1969 newspaper) the same 24. Not yet: `/v1/audio/transcriptions` and `/v1/audio/translations`
  (Ollama's speech-to-text routes).

### Weight layouts (Q4_K, Q6_K, IQ4_NL, IQ2_XXS, NVFP4)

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

IQ4_NL is repacked like Q4_0 (block bodies first, then the f16 scales
packed two per word). IQ4_XS is turned into it on upload: its blocks of 256
weights have the same 4-bit codes, 16 bytes for each 32 weights, but one f16
scale d and eight signed 6-bit scales, whose products with d become the eight
f16 scales of IQ4_NL (136 → 144 bytes, 6% more VRAM; rounded like Q4_K's).
Repacked like Q4_0 too is IQ2_XXS (256-element blocks of 66 bytes, 2.06 bits
per weight): each 8 weights are an index into a codebook of 256 patterns of
magnitudes (8, 25 or 43) and 7 sign bits, the eighth making the number of
negative ones even, and each 32 weights share a 4-bit scale. The codebook is
llama.cpp's; kernels copy it to workgroup memory first
(`shaders/quant/iq2_xxs.wgsl`). NVFP4 (64-element blocks: four unsigned E4M3 scales,
one per 16 elements, then 32 bytes of e2m1 codes, 36 bytes in all) is
uploaded unchanged; robit's Inkling 2 conversions add an F32 scale per
expert (`ffn_*_exps.scale`), applied to each expert's product.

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
`gemma4-assistant`: 4 layers, 1024 wide and about 470M parameters for 26B
and 31B, 256 wide for E4B). When the
model has one, `run` loads it onto the last device (`Model::load_draft`, code
in `engine/src/model/draft.rs`, after llama.cpp's `gemma4-assistant.cpp` and
`common/speculative.cpp`):

* The draft has no key/value projections. Its sliding-window layers read the
  main model's last sliding-window layer's cache, and its global layer the last
  global layer's (for E2B and E4B, the layers whose caches those reuse: 22 and
  23), so both must be on the last device. A sliding-window query sees the
  keys less than a window behind it, as in the main model.
* One draft step takes `[main embedding of the previous token × √n_embd ;
  h]`, projects it to 1024 (`nextn.pre_projection`), runs the 4 layers with
  queries rotated at one fixed position (where the first drafted token will
  go; every step of a round reuses it), and picks the top token from the
  draft's own tied embedding (no softcap). `h` is the main model's
  final-normed hidden state for the first step and the draft's
  `nextn.post_projection(output_norm(x))` after that.
* A round drafts some tokens (see [draft length](#draft-length)), runs the
  previous token plus the drafts through the main model in one batch, and samples every row
  as usual (`Model::verify_rows`, penalties applied on the host by
  `Sampler::penalize_top` to the top `k` + `repeat_last_n` candidates, which
  is exact). Drafts are kept up to the first one that differs from the
  model's own pick, and that pick is kept too, so the output has exactly the
  plain distribution (greedy output is identical, up to rounding: see the
  accuracy notes under [Multi-token prediction (Qwen 3.5 and
  3.6)](#multi-token-prediction-qwen-35-and-36)). The cache is cut back past
  the rejected drafts.
* It's off for JSON output and for penalties that can raise a logit.
* Verify batches (2 to 8 tokens) use `mul_mat_vec_mt`, a matrix-vector kernel
  that reads each weight once for up to 8 tokens, 2 rows per subgroup (with
  the batched matmul, a 4-token verify on gemma4:31b took 1.1 s, now 0.36 s;
  one token takes 0.125 s).
* `run`, `bench` and `serve` keep room for the draft on the last device when
  placing layers (`LoadOptions::draft`: its weights, about 5% for layout and
  64 MiB of buffers), and [automatic placement](#automatic-placement) keeps
  the layers whose caches it reads there too. When no arrangement holds the
  model with that room, the draft isn't loaded.

Default: with `VKLLM_DRAFT` unset it drafts up to 3 tokens at temperature
≤ 0.5 and is off above that. Measured with fixed counts on gemma4:31b over
4 GTX 10/16-series cards (power-capped), 150 tokens, before the
[draft length](#draft-length) tuner:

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
costs about 3.4 ms. On gemma4:e4b (one Tesla P40, greedy, 256 tokens of
code) 3 drafts give 42.9 tok/s against 37.4 without (60% accepted; 2 drafts
41.5, 1 draft 37.1); on a short poem they cost time (64 tokens in 2.2 s
against 1.7 s). `run -v` prints the acceptance rate, and
`VKLLM_DRAFT_TIMING=1` prints the time spent drafting and verifying.

### Speculative decoding with Inkling 2's draft model

inkling-2-mini's tag carries a DSpark draft model (llama.cpp's name; the
GGUF arch is `dflash`, with a Markov head): 3 layers 2304 wide (24 query
and 8 key/value heads of 128, a 9216-wide SwiGLU MLP), 750 MB of BF16
weights. `run` and `serve` load it onto the last device
(`Model::load_draft`, code in `engine/src/model/spark.rs`, after llama.cpp's
`src/models/dflash.cpp`, `dspark.cpp` and the `draft-dspark` driver in
`common/speculative.cpp`):

* **Features**: the draft reads four of the main model's states per token
  (`dflash.target_layers` 5, 23, 41 and 48, counting layer runs as llama.cpp
  does: the stream going into run 5, in the prelude, and into runs 23 and
  41, in the second and third passes over the loop core, and the
  final-normed output). Every batch the main model runs (prompts, images,
  verify batches, plain steps) is passed on: per draft layer, a learned
  weighted sum of the four, RMS-normed, is projected to keys (RMS-normed per
  head, then rotated, NeoX-style with base 10⁶, at the token's position)
  and values in the draft's own KV cache. The Markov head's own mix of the
  four (`f_rnn`) is kept for the last 16 positions. So the layers it reads
  must be on the last device: with the loop core, the whole model. With
  the draft, and without `--split`, every layer goes to the last device
  when the model, its cache and the draft fit in 95% of its free memory
  (the share layers are otherwise dealt by stops at 85%); a 24 GB card
  holds them at a 32K context (`--gpu 1,2` on two Tesla P40s puts all of it
  on the second). When they don't fit, or with `--split`, the layers are
  shared out without room for the draft, which isn't used (`draft model not
  used: the draft model reads layer 5, which isn't on the last device …`).
* **A block** drafts up to 7 tokens at once (`dflash.block_size` 8): its
  first row is the sampled token that the cache doesn't hold yet (the main
  model's embedding of it, RMS-normed with the draft's `token_embd_norm`),
  the others learned mask embeddings, at the positions they will take. The
  three layers (a 1025-position sliding window, full attention, a sliding
  window) attend over the cache and the whole block without a causal mask,
  every row with the first row's window, and the final-normed rows go
  through the main model's output matrix (no softcap).
* **The Markov head** then picks the drafts in order: from a 256-wide state
  (zeros at first), the previous token's `markov_w1` row (the block's first
  token, then each draft), the row's hidden state and the `f_rnn` of the
  token before the block, a joint projection gives a gate, a candidate and
  an output; the state becomes `cand + gate·(state − cand)`, and
  `markov_w2 · tanh(output) + bias`, added to the row's logits and
  softcapped at 30, picks the draft (argmax). The whole block, the head's
  token choices included, runs on the GPU in one submission: on a Tesla P40
  about 6 ms for one draft and 11 ms for four.
* The main model verifies the first token plus the drafts in one batch as
  with the other draft models (see [Gemma 4's](#speculative-decoding-with-gemma-4s-draft-model)),
  so the output has exactly the plain distribution. Keys and values that
  rejected drafts left in the draft's cache sit at positions the next block
  overwrites before reading them.
* `run` and `serve` keep room on the last device for the draft's weights,
  KV cache (two sliding-window rings and one full-length cache, for the
  context chosen) and scratch when placing the model (`LoadOptions::draft`).
* The tag's `draft_num_predict` (4) is the most drafted per round; how many
  are, the [draft length](#draft-length) tuner picks.
* **Checked** against llama.cpp's driver on the CPU (`engine/tests/inkling.rs`,
  rounds of 4 drafts on a chat prompt, while both runs start a round at the
  same place): 16 of 18 blocks drafted exactly llama.cpp's tokens (the other
  two part at their second and third drafts), the block rows' logits before the Markov head
  are within 5% of their range (mean 1.3%), and vkllm accepted 54 of 156
  drafts where llama.cpp accepted 57. Greedy output with 1, 4 and 7 drafts
  is the same as without.

On a Tesla P40 the draft barely pays. A step costs 47 ms without drafts
and 70, 87, 105 and 121 ms with 1 to 4 (each token of the verify batch
reads its own 8 experts in each of 48 layer runs), and about half of the
first drafts are accepted, so one draft yields about 1.5 tokens for 1.49×
the time. Over four prompts of 200 tokens (greedy, and at the model's
default temperature of 1): the tag's 4 drafts per round run at 16.2–16.6
tokens/s against 21.1–21.6 without the draft, one draft per round at
21.5–22.0, and the [draft length](#draft-length) tuner, which settles on 0
or 1, at 21.2–22.1 (through `serve`, where its measurements carry over
between requests, 21.1–21.5 against 21.2–21.3 without the draft and
21.2–21.8 with one). The draft costs about 1 GB of VRAM on the last device.

### Speculative decoding with Ergo's draft model

Ergo's DSpark draft model (`Ergo-dspark-Q8_0.gguf`, 3.4 GB) is a separate
file: `vkllm run Ergo-IQ2_XXS-Q2_K.gguf --draft Ergo-dspark-Q8_0.gguf`. It is
5 layers like the main model's dense one (`dflash`, `engine/src/model/spark.rs`), and
is loaded onto the last device, where it takes the room of about 180 experts.

* **Features**: it reads the hidden states going into layers 2, 17, 32, 47 and
  62 of every token the main model runs, side by side, through one projection
  (`fc`) and an RMS norm. Each of its layers turns that into keys and values in
  its own cache. The main model's layers are spread over the devices, so each
  copies the states of its own to host memory, and the draft model takes them
  in after the batch, 128 tokens at a time.
* **A block** drafts up to 8 tokens in one submission: a row with the token
  sampled last and rows with the mask token, attending to the cache and to
  each other without a causal mask, then the main model's output matrix.
* **The Markov head** picks the drafts one after the other, adding to a row's
  logits a bias that depends on the token before (`markov_w2 · markov_w1[token]`).
* **The confidence head** estimates for each draft how likely the main model is
  to accept it if it accepted those before.
* **Large values**: the weights were trained in BF16, and the last layers'
  attention values reach beyond 100,000, more than the f16 the KV caches hold
  (65,504). They are cached divided by 256 (`vnorm` 2 of `qk_rope_store`), and
  attention's output is multiplied by it again.

The main model then verifies the drafts in one batch, as with [Inkling 2's
draft model](#speculative-decoding-with-inkling-2s-draft-model).

**It doesn't pay while experts come from a drive.** Writing a short function
and explaining it, 45 of 50 drafts were accepted, and yet tokens came no faster
than without the draft model: the drive is what everything
waits for, and each drafted token needs its own experts from it (a step that
verifies 8 drafts took 7 times as long as one without any). It also takes the
VRAM of about 180 experts, and keeps long prompts from being read [layer by
layer](#experts-streamed-from-disk). It is for machines that hold the experts
in memory.

### Draft length

How many tokens pay to draft depends on the model, the hardware and the
text: a verify batch costs more per extra token where the weights are read
once per token (each token of a mixture of experts reads its own experts:
on a Tesla P40, inkling-2-mini's verify batch of 1 + 4 tokens costs 2.6×
one token), and acceptance drops with temperature. So unless
`VKLLM_DRAFT` fixes the count, each round's count is picked
(`DraftTuner` in `engine/src/generate.rs`) as the one expected to give the
most tokens per second, up to the most allowed (the request's or the
model's `draft_num_predict`, else 3 at temperature ≤ 0.5):

* each count's step time (drafting plus verifying) is measured as a moving
  average, and each draft's chance of being accepted once the ones before
  it were is counted (with a prior worth two tries at the previous draft's
  chance, so drafts rarely tried are expected to do about as well as the
  last one tried);
* expected tokens per step with `n` drafts are `1 + p₁ + p₁p₂ + …`;
* it drafts the most until the first draft has been tried 8 times, then
  uses the best count it has timed, first timing an untimed neighbour of
  it, and every 32nd step re-times a neighbour;
* what it measured stays with the loaded model, so the next request starts
  from it (the acceptance counts at reduced weight, at most 16 tries' worth:
  the next text may be different, or at another temperature).

Ergo's draft model tells how sure it is of each draft, so its count is picked
otherwise (`DraftTuner::keep`): it always drafts the most (8, or the
`draft_num_predict` option), which next to reading experts from disk costs
nothing, then only the first drafts of the block that are worth it are
verified: the count `n` with the most expected tokens per second,
`(1 + p₁ + p₁p₂ + …) / (1 + c · n)`. The chances `p` are the confidences,
scaled by how the last ones turned out (which also covers temperature), and
`c`, what one more token adds to a step, comes from a line fitted to the
steps' times (0.6 of a step without drafts before any were timed: a token
shares few of its experts with its neighbours).

`VKLLM_DRAFT_TIMING=1` prints the step times and acceptance counts after
each response. Measured over four prompts (code, a story, an explanation, a
script; 200 tokens each) on Tesla P40s (`--gpu 1,2`):

| Model (devices) | Sampling | No drafts | Fixed count | Tuned (up to it) |
|---|---|---|---|---|
| gemma4:e4b (one P40) | greedy | 36.9 | 34.7 (3) | 39.9 |
| gemma4:26b (one P40) | greedy | 36.5 | 42.4 (3) | 43.6 |
| gemma4:31b (two P40s) | greedy | 8.6 | 11.1 (3) | 11.2 |
| qwen3.6:35b (two P40s) | greedy | 40.1 | 49.4 (2) | 49.6 |
| qwen3.6:35b (two P40s) | the tag's (temperature 1) | 40.0 | 49.5 (2) | 49.4 |
| inkling-2-mini (one P40) | greedy | 21.2 | 16.2 (4), 22.0 (1) | 21.3 |
| inkling-2-mini (one P40) | default (temperature 1) | 21.4 | 16.5 (4), 21.5 (1) | 21.8 |

Tokens per second, means of two to four runs, interleaved in both orders,
with `run` (so each prompt starts without measurements); the fixed counts are the defaults
before the tuner (Gemma 4's 3 and the tags' `draft_num_predict`). Gemma 4
drafts only at temperature ≤ 0.5 by default. The tuner gains most where the
text drafts poorly: on gemma4:e4b's story prompt 36.0 tokens/s against
25.1 with 3 drafts. Where the count it may use is the best one, it is
within 1% of it; on inkling-2-mini, greedy, it ran 3% under one fixed
draft, mostly its first steps at 4 drafts on each new prompt (through
`serve`, 1% under).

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
* **Opt-in** (unlike [Qwen 3.5 and 3.6's](#multi-token-prediction-qwen-35-and-36)):
  `run` and `serve` load the head only when `VKLLM_DRAFT` is 1 or more
  (`LoadOptions::nextn`, from `nextn_from_env`); otherwise the model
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

### Multi-token prediction (Qwen 3.5 and 3.6)

qwen3.6:27b and qwen3.6:35b store one multi-token prediction ("NextN")
block after their layers (`blk.64` and `blk.40`, `nextn_predict_layers` 1),
and their Ollama parameters set `draft_num_predict` to 3 and 2. vkllm loads
it onto the last device, beside the output matrix, and drafts with it the
way it does with [Nemotron 3.5's head](#multi-token-prediction-nemotron-35)
(`engine/src/model/mtp.rs`, after `graph_mtp` in llama.cpp's `qwen35.cpp`
and `qwen35moe.cpp` and its `draft-mtp` driver in `common/speculative.cpp`):

* From the trunk's final-normed hidden state `h` at position p and the
  embedding of the token at p + 1, the head predicts the token at p + 2:
  `x = eh_proj · [rms(embedding) · enorm ; rms(h) · hnorm]`, then a layer
  like the trunk's full-attention ones (`qwen35::build_nextn`, shaped like
  the last of them): `attn_norm`, gated attention with its own KV cache, q
  and k norms and the trunk's rotary embedding, `post_attention_norm` and
  the trunk's kind of feed-forward (the dense SwiGLU MLP for 27b, 256
  experts and the shared expert for 35b); then `h' = rms(x) ·
  shared_head_norm` and the trunk's output matrix. The GGUF's norm weights
  already hold `1 + w`.
* Each pair is rotated at the position of its token (p + 1), always
  through the M-RoPE kernel with explicit positions (`Mtp::write_positions`),
  so text and images take the same path: a pair whose token is an image
  placeholder uses its row of the image's embeddings as the token
  embedding, and the image's own positions.
* A round drafts n tokens as for Nemotron: the first from the waiting hidden
  state and the token just sampled, each further one from the head's own
  `h'` and its previous draft, at the next position, one row per step.
  (When llama.cpp's head outputs only some rows of a batch, it hands back
  the batch's first hidden states rather than those rows', so a reference
  built on its API must run the first draft step on its own too, as its
  `draft-mtp` driver does.)
* The Gated DeltaNet layers' states only move forward, so a verification
  batch saves each layer's convolution window and `head_dim × head_dim`
  state per value head after every row but the last (`ssm_conv_snap` and
  `gdn_scan_snap`, variants compiled from the same shaders with their
  `//!if snap` blocks; other batches run the plain kernels). Rejected drafts
  are taken back by restoring the states after the last accepted row at
  the start of the next batch; the head's pairs past that row are
  overwritten. At most 4 drafts per round (`MTP_MAX_DRAFT`).
* **On by default**: `run` and `serve` load the head unless `VKLLM_DRAFT`
  is `0` (`LoadOptions::nextn`: `Nextn::Auto`, from `nextn_from_env`).
  Drafts per round: `VKLLM_DRAFT`, else the request's `draft_num_predict`
  (the tags' parameters: 3 for 27b, 2 for 35b, at every temperature), else
  3 at temperature ≤ 0.5 and none above. Drafting is off for JSON output
  and for penalties that can raise a logit, as with Gemma 4; the tags'
  `presence_penalty` 1.5 only lowers logits, so they draft.
* Memory on the last device: the head's weights (0.29 GB for 27b, 0.55 GB
  for 35b) count with the output weights when layers are placed; its KV
  cache takes 4 KiB (27b) or 2 KiB (35b) per position. Every device keeps 4
  snapshots of its Gated DeltaNet layers' states: about 600 MiB in all for
  27b (48 layers of 3.1 MiB) and 250 MiB for 35b (30 layers of 2.1 MiB).
  That's enough to move qwen3.6:27b from one Tesla P40 to two (below).
* **Accuracy** (`engine/tests/qwen35_mtp.rs`, against llama.cpp's head on
  the CPU, after a 56-token chat prompt): the trunk's next token and the
  head's three greedy drafts equal llama.cpp's for both models, with the
  head's logits at most 1.3 apart over a range of 33 (mean 0.20) for 35b
  and 0.6 over 31 (mean 0.09) for 27b. Greedy generation gives the same 64
  tokens with 1, 2 and 4 drafts as without. With a wrong draft at every
  place in turn, the drafts after the rollbacks equal a fresh run's, with
  logits within 0.0008 for 27b and 0.33 over 38 for 35b (whose experts
  round differently in batches of 2 to 5 rows than in one of 16). The
  vision test also drafts after an image and must give the same greedy
  text. "Without" means a run that takes the prompt the way drafting does:
  all but its last token in one batch, then the last token alone, whose row
  seeds the head. A plain run takes the whole prompt in one batch, and the
  8-bit matmuls round that last row differently from a single token's float
  path; that alone can flip a near-tie later on (after the picture, 35b's
  plain run picked " highlight" over " visually" 25 tokens in, 25.85 against
  25.80, and the drafting run the other). Verification batches (2 to 5 rows) and
  single tokens agree within 0.0001, so with the same prompt split drafting
  repeats the plain run token for token.

Why it's on by default: measured on two Tesla P40s, 256 tokens without
thinking, the mean of 2 runs (runs of the same setting differ by up to 0.6
tok/s, sampled ones by up to 3 tok/s, since a different text is accepted
differently). Code: a Python function at temperature 0 (greedy, but with
the tags' presence penalty) and at the tags' own temperature 1 (top_k 20,
top_p 0.95; one run each for the 35b); prose: an essay at temperature 1.
Bold: the tags' default.

| `VKLLM_DRAFT` | 35b code, temp 0 | code, temp 1 | prose, temp 1 | 27b code, temp 0 | code, temp 1 | prose, temp 1 |
|---|---|---|---|---|---|---|
| 0 (no head) | 39.5 tok/s | 39.3 | 39.5 | 10.1 tok/s | 10.0 | 10.1 |
| 1 | 47.8 (92%) | 47.7 (91%) | 42.7 (72%) | 11.7 (95%) | 11.4 (89%) | 10.3 (72%) |
| 2 | **54.2** (87%) | **51.4** (81%) | **42.9** (59%) | 13.3 (88%) | 13.3 (86%) | 10.3 (57%) |
| 3 | 59.6 (88%) | | 39.8 (49%) | **14.9** (89%) | **12.8** (71%) | **9.8** (48%) |
| 4 | 53.9 (72%) | | 34.3 (37%) | 14.2 (77%) | | 9.0 (40%) |

(Percentages: drafts accepted. Rows 4 are one run.) On the 35b one token
takes about 25 ms, while drafting 2 tokens takes 6 ms and verifying them
(3 rows) 44 ms, because the rows of a verification batch read the
attention, Gated DeltaNet and shared-expert weights once (only the 8
routed experts are each row's own): 2 accepted drafts give 3 tokens in
50 ms. The dense 27b gains
less: one token takes 99 ms, a 2-row verification 159 ms and a 4-row one
223 ms, since the few-token matrix kernel (`mul_mat_vec_mt`) costs on a
P40 about 1.6 times a single token's time for 2 tokens of Q4_K weights
(its inputs, read once per row, not its weights, seem to be the limit).
On sampled prose the 27b's default 3 drafts lose 3%, where 1 or 2 drafts
gain 2%. With the head loaded but nothing drafted (JSON
output, or `bench`), the 35b's pp512 is 619 instead of 632 tok/s and tg128
38.4 instead of 39.4: the head's catch-up runs one more attention and
feed-forward block over every token. The 27b moves from one P40 to two
(above): pp512 237 instead of 187 (pipelined prompts), tg128 9.8 instead
of 10.0.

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
