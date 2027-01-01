# llmserve

<p align="center">
  <img src="icon.svg" alt="llmserve icon" width="128" height="128">
</p>

<p align="center">
  <a href="https://github.com/AlexsJones/llmserve/actions/workflows/ci.yml"><img src="https://github.com/AlexsJones/llmserve/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://crates.io/crates/llmserve"><img src="https://img.shields.io/crates/v/llmserve.svg" alt="Crates.io"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"></a>
</p>

**Any model. Any backend. One TUI to serve them all.**

If you're like me, you've got dozens of GGUF and MLX models scattered across LM Studio, HuggingFace cache, and random directories — and you want to quickly spin one up with whichever inference engine happens to be installed. llmserve is the front door for that. It finds your models, finds your backends, and gets out of the way.

It auto-detects nine locally installed inference engines (llama-server, KoboldCpp, LocalAI, Lemonade, MLX, Ollama, vLLM, LM Studio, and FastFlowLM), discovers model files across multiple locations, and lets you launch servers with live log output — all from a single interactive TUI. No config files to write, no CLI flags to remember.

> **Sister project:** Use [llmfit](https://github.com/AlexsJones/llmfit) to figure out *which* models fit your hardware, then use llmserve to actually *run* them.

![demo](demo.png)

---

## Install

### Quick install (macOS / Linux)
```sh
curl -fsSL https://llmserve.axjns.dev/install.sh | sh
```

### Homebrew
```sh
brew trust AlexsJones/llmserve
brew tap AlexsJones/llmserve
brew install llmserve
```

> Homebrew 5.1.15+ refuses to load formulae from untrusted third-party taps, so `brew trust` is required before `brew install`. On older versions the `brew trust` line is unnecessary (and unavailable); skip it.

### Cargo
```sh
cargo install llmserve
```

### From source
```sh
cargo install --path .
```

---

## Usage

```
llmserve
```

The TUI has three panels:

| Panel | Position | Toggle | Description |
|-------|----------|--------|-------------|
| **Sources** | Left | `1` | File tree of model locations with counts and serving indicators |
| **Models** | Center | Always on | Searchable, sortable model table with serve status |
| **Serve/Logs** | Right | `3` | Running server cards + live backend output logs |

Focus cycles between visible panels with `Tab`. Resize the focused panel with `Shift+Left`/`Shift+Right`.

### Keybindings

| Key | Action |
|-----|--------|
| `Tab` | Cycle focus: Sources -> Models -> Logs |
| `1` / `3` | Toggle sources / logs panel |
| `j`/`k` | Navigate (works in focused panel) |
| `g`/`G` | Jump to top / bottom |
| `Ctrl-d`/`Ctrl-u` | Half page down / up |
| `Shift+Left`/`Right` | Resize focused panel |
| `Enter` | Models: open serve dialog / Sources: filter by source |
| `Space` | Sources: expand/collapse node |
| `a` | Add model directory (with tab-completion) |
| `x` | Remove custom directory (sources panel) |
| `/` | Search / filter models by name |
| `b` | Pick default backend |
| `f` | Cycle format filter (All / GGUF / MLX) |
| `o` | Cycle sort (Name / Size / Source) |
| `s` | Stop a server |
| `S` | Stop all servers |
| `w` | Toggle log word wrap |
| `C` | Clear dead server logs |
| `r` | Refresh models and backends |
| `t` | Cycle theme |
| `q` | Quit |

### Serve dialog

When you press `Enter` on a model, a confirmation dialog opens:

| Key | Action |
|-----|--------|
| `h`/`l` or `Left`/`Right` | Cycle through backends (shows availability + already-serving status) |
| `p` or `Tab` | Edit port number |
| `Enter`/`y` | Launch server |
| `Esc`/`n` | Cancel |

The dialog shows the resolved preset for the selected backend (context size, flash attention, batch size, GPU layers, extra args). It only cycles backends that can launch the selected entry. A registry row such as `ollama:llama3` or `lmstudio:org/name` is not a file on disk, so llama-server and KoboldCpp are not offered for it. A GGUF that LM Studio saved under its models directory is a normal file and still is.

---

## Features

- **Auto-detects inference backends** — llama-server, KoboldCpp, LocalAI, Lemonade, MLX (Apple Silicon), Ollama, vLLM, LM Studio, FastFlowLM
- **Source tree** — collapsible file tree showing all model locations with model counts and green dots for serving models
- **Add directories live** — press `a`, type a path with tab-completion, and the directory is scanned immediately and persisted to config
- **Filter by source** — click a source in the tree to show only its models
- **Per-backend presets** — context size, batch size, GPU layers, threads, and extra CLI args per backend
- **Serve multiple models** — run different models on different backends simultaneously, each on its own auto-assigned port
- **Live log output** — stdout/stderr from inference backends streams into the logs panel in real-time with color-coded error/warning highlighting
- **Crash diagnostics** — when a server exits, its logs are preserved so you can see exactly what went wrong
- **Word wrap** — press `w` to wrap long log lines in the logs panel
- **Resizable panels** — Shift+arrows to grow/shrink any focused panel
- **Toggleable panels** — `1` hides/shows sources, `3` hides/shows logs
- **7 themes** — Default, Dracula, Solarized, Nord, Monokai, Gruvbox, Catppuccin Mocha
- **Vision model support** — auto-detects `mmproj` projector files and passes `--mmproj` to llama-server

---

## Configuration

The file is created on the first successful save. `dirs::config_dir()` decides the directory:

| OS | Path |
|----|------|
| Linux | `$XDG_CONFIG_HOME/llmserve/config.toml`, or `~/.config/llmserve/config.toml` when `XDG_CONFIG_HOME` is unset |
| macOS | `~/Library/Application Support/llmserve/config.toml` |
| Windows | `%APPDATA%\llmserve\config.toml` |

A file that does not parse is an error. llmserve prints it and leaves the file unchanged, so a later save cannot replace it with defaults. A missing file starts from the defaults below.

```toml
# Extra directories to scan for model files
extra_model_dirs = [
    "/path/to/more/models",
]

# Global defaults
preferred_port = 8080
# Loopback by default. Set "0.0.0.0" to listen on every interface.
preferred_host = "127.0.0.1"
default_ctx_size = 8192
flash_attn = true

# Preferred backend on startup (auto-detected if not set)
# default_backend = "llama-server"

# theme = "Dracula"
```

### Backend presets

Each backend has its own preset that overrides global defaults. Missing fields fall back to the global value.

```toml
[presets.llama-server]
ctx_size = 8192
flash_attn = true
batch_size = 2048
gpu_layers = -1          # -1 = all layers to GPU
threads = 8
extra_args = ["--mlock", "--cont-batching"]

[presets.koboldcpp]
ctx_size = 8192
gpu_layers = -1
port = 5001

[presets.localai]
ctx_size = 8192
port = 8080

[presets.mlx]
ctx_size = 4096
port = 8081

[presets.lemonade]
ctx_size = 4096
port = 8000

[presets.fastflowlm]
port = 52625
```

| Field | Type | Description |
|-------|------|-------------|
| `ctx_size` | integer | Context window size |
| `host` | string | Bind address |
| `port` | integer | Bind port |
| `flash_attn` | boolean | Enable flash attention (llama-server) |
| `batch_size` | integer | Batch size for prompt processing |
| `gpu_layers` | integer | GPU layers to offload (-1 = all) |
| `threads` | integer | CPU threads for inference |
| `extra_args` | string[] | Extra CLI arguments passed to the backend |

---

## Backend detection

llmserve detects 9 backends at startup. On Windows, binary lookup uses `where`; on macOS and Linux it uses `which`.

| Backend | Launches a local file | Registry rows | Detection | Env override |
|---------|------------------------|---------------|-----------|-------------|
| llama-server | GGUF | — | `llama-server` on `PATH` | — |
| KoboldCpp | GGUF | — | `koboldcpp` binary, or `GET /api/v1/model` on `:5001` | `KOBOLDCPP_HOST` |
| LocalAI | GGUF | — | `local-ai` binary, `GET /v1/models` on `:8080`, or a `localai/localai` container | `LOCALAI_HOST` |
| Lemonade | GGUF | listed as `lemonade:<id>`, not launched | `lemonade` binary, or `GET /api/v1/health` on `127.0.0.1:8000` | `LEMONADE_HOST` |
| MLX | MLX directory (macOS) | — | `python3 -c "import mlx_lm"` | — |
| Ollama | — | listed as `ollama:<name>`, not launched | `GET /api/tags` on `:11434` | `OLLAMA_HOST` |
| vLLM | — | — | `vllm` binary, or `GET /v1/models` on `:8000` | `VLLM_HOST` |
| LM Studio | — | listed as `lmstudio:<id>` when the file is not already on disk; on-disk GGUF is launched like any other file | `GET /v1/models` on `127.0.0.1:1234` | `LMSTUDIO_HOST` |
| FastFlowLM | — | listed as `fastflowlm:<id>`, not launched | `flm` binary, or `GET /v1/models` on `127.0.0.1:52625` | `FLM_HOST` |

MLX is passed `--host` as well as `--port`. The default host is `127.0.0.1`. vLLM is detected, and its preset exists, but launch still refuses a local GGUF: vLLM wants a Hugging Face model id.

## Model discovery

| Source | Linux and macOS | Windows |
|--------|-----------------|---------|
| LM Studio | `~/.lmstudio/models/` and, when present, `~/.cache/lm-studio/models/` | `%USERPROFILE%\.lmstudio\models` when that directory exists, otherwise `%LOCALAPPDATA%\LM Studio\models`. `~\.cache\lm-studio\models` is also scanned when it exists. |
| llama.cpp | `$LLAMA_CACHE`, or `~/.cache/llama.cpp/` (macOS: also `~/Library/Caches/llama.cpp`); and `~/.cache/llm-models/` | `%LOCALAPPDATA%\llama.cpp`; and `%USERPROFILE%\.cache\llm-models` when that directory exists, otherwise `%LOCALAPPDATA%\llm-models` |
| llmfit | `~/.cache/llmfit/models/` | `~\.cache\llmfit\models` |
| Hugging Face | `$HF_HOME/hub` when `HF_HOME` is set, otherwise `~/.cache/huggingface/hub`. Every `.gguf` file, and MLX repos whose folder name contains `mlx` (for example `models--mlx-community--…`) | same |
| Ollama, Lemonade, FastFlowLM | API. The path is a placeholder (`ollama:<name>`, `lemonade:<id>`, `fastflowlm:<id>`), not a file | same |
| LM Studio API | `lmstudio:<id>` for models the API lists that were not already found on disk | same |
| Custom | `extra_model_dirs` in config | same |

A split model (`…-00001-of-00003.gguf`) is one entry with the size of all its parts. Git LFS pointers, files that are not GGUF, and split models with a missing part are left out, and the status bar says how many. Models are named after their file, so each quant in a folder has its own name.

---

## Development

```sh
make build       # Debug build
make test        # Unit + integration tests (CI-safe)
make test-local  # All tests including local model serve rotation
make clippy      # Lint
make fmt         # Format
make install     # Install to ~/.cargo/bin
```

## Project structure

```
src/
  main.rs       — Terminal init/restore, main loop
  lib.rs        — Module exports for integration tests
  app.rs        — App state, input modes, navigation, filtering, serve lifecycle
  backends.rs   — Backend detection (9 backends: llama-server, KoboldCpp, LocalAI, Lemonade, MLX, Ollama, vLLM, LM Studio, FastFlowLM)
  config.rs     — Config + per-backend presets, load/save TOML
  events.rs     — Crossterm event handling, vim-style keybindings
  models.rs     — Model discovery from disk + APIs
  server.rs     — Server launch/monitor/stop, non-blocking log capture
  theme.rs      — 7 color themes
  ui.rs         — Ratatui rendering (3-panel layout, popups, log viewer)
tests/
  serve_integration.rs — Integration tests (serve, verify HTTP, rotate backends)
```

---

## Companion to llmfit

llmserve is designed as a companion to [llmfit](https://github.com/AlexsJones/llmfit):

- **llmfit** answers: *"Which models fit my hardware?"* — scores models across quality, speed, fit, and context
- **llmserve** answers: *"Let me serve this one right now"* — picks a model, picks a backend, launches it

Both share the same TUI patterns (vim keys, ratatui, crossterm) and theme system.

## Roadmap

Milestone feature sets for 0.1, 0.2, and 1.0 are in [ROADMAP.md](ROADMAP.md).

## License

[MIT](LICENSE)
