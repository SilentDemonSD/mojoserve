# Install

You need a 64-bit computer and a model in GGUF format (Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0 or F16).

## One command

Linux and macOS:

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
```

Windows, in PowerShell:

```powershell
irm https://mojoserve.mysterysd.in/install.ps1 | iex
```

The script picks the file for your system and, on Linux, for an NVIDIA card. It checks it against the published SHA-256 sum and adds `mojoserve` to your `PATH`. It needs no administrator rights. Run it again to update.

| System | Folder |
|---|---|
| Linux and macOS | `~/.local/bin` |
| Windows | `%LOCALAPPDATA%\Programs\MojoServe` |

Set `MOJOSERVE_DIR` to use another folder. To remove MojoServe, delete the file.

## Download

| System | Intel and AMD | ARM |
|---|---|---|
| Linux | [`mojoserve-linux-amd64`](https://github.com/SilentDemonSD/mojoserve/releases/latest/download/mojoserve-linux-amd64) | [`mojoserve-linux-arm64`](https://github.com/SilentDemonSD/mojoserve/releases/latest/download/mojoserve-linux-arm64) |
| Windows 10 and 11 | [`mojoserve-windows-amd64.exe`](https://github.com/SilentDemonSD/mojoserve/releases/latest/download/mojoserve-windows-amd64.exe) | [`mojoserve-windows-arm64.exe`](https://github.com/SilentDemonSD/mojoserve/releases/latest/download/mojoserve-windows-arm64.exe) |
| macOS 13 or newer | [`mojoserve-macos-amd64`](https://github.com/SilentDemonSD/mojoserve/releases/latest/download/mojoserve-macos-amd64) | [`mojoserve-macos-arm64`](https://github.com/SilentDemonSD/mojoserve/releases/latest/download/mojoserve-macos-arm64) |

## NVIDIA graphics cards

Add `--gpu` to run the model on the card:

```bash
mojoserve serve model.gguf --gpu
```

You need the normal NVIDIA driver, not the CUDA toolkit. Cards from the RTX 30 series on also use their tensor cores for prompts. The Windows files above can already do this. On Linux, the script above picks one of these files when it finds the driver. They also run without a card but need glibc 2.27 or newer:

| Linux with a card | File |
|---|---|
| Intel and AMD | `mojoserve-linux-amd64-gpu` |
| ARM | `mojoserve-linux-arm64-gpu` |

Tested on an RTX 4060 Laptop, on Windows 11 and on Ubuntu inside WSL, and on a Jetson Orin Nano Super with the ARM file. Other cards have not been tested.

## Requirements

Intel and AMD processors need AVX2, which most have since 2015. On a Mac with an M chip, choose ARM.

Linux and macOS:

```bash
curl -L -o mojoserve https://github.com/SilentDemonSD/mojoserve/releases/latest/download/mojoserve-linux-amd64
chmod +x mojoserve
./mojoserve serve model.gguf --web
```

Windows, in PowerShell:

```powershell
curl.exe -L -o mojoserve.exe https://github.com/SilentDemonSD/mojoserve/releases/latest/download/mojoserve-windows-amd64.exe
.\mojoserve.exe serve model.gguf --web
```

The Windows and macOS files are not signed. If you download them with a browser, the system may ask you to confirm before the first start.

It is one file. It needs no Python, no Mojo and no system libraries, and it picks the right code for the processor when it starts. To remove it, delete the file.

## Docker

```bash
docker build -t mojoserve .
docker run -p 127.0.0.1:8000:8000 -v /path/to/model.gguf:/model.gguf:ro mojoserve
```

The image holds only the program and is about 3 MB. It builds for `linux/amd64` and `linux/arm64`. Options go after the model path:

```bash
docker run -p 127.0.0.1:8000:8000 -v /path/to/model.gguf:/model.gguf:ro mojoserve /model.gguf --web --users 4
```

## From source

Build on Linux x86-64. You need Node.js, Mojo 1.3 and Zig, which is used as the C compiler.

```bash
pip install mojo==1.3.0 ziglang==0.17.1
sh build.sh
./build/mojoserve-linux-amd64 serve model.gguf
```

The same computer can build for the other systems. Name the ones you want, for example `sh build.sh windows-amd64 macos-arm64`. The Windows files and the Linux files for graphics cards also need `pip install max-core==26.8.0`, because Mojo uses it to compile for the card.

## Commands

| Command | What it does |
|---|---|
| `mojoserve chat MODEL` | Chat in the terminal. No server is started and no port is opened |
| `mojoserve serve MODEL` | Start the API |
| `mojoserve serve MODEL --web` | Start the API and the web chat |
| `mojoserve version` | Show the version |
| `mojoserve help` | Show the options |

## Options

| Option | Default | Meaning |
|---|---|---|
| `--web` | off | Add the web chat at the same address |
| `--host` | `127.0.0.1` | IPv4 address to listen on. The Docker image uses `0.0.0.0` |
| `--port` | `8000` | Port to listen on |
| `--weights` | `4-bit` | `8-bit` is more accurate, slower and larger. Use it with a Q8_0 or F16 file |
| `--users` | `8` | Replies running at the same time. Others wait in line |
| `--context` | `2048` | Most tokens in one chat |
| `--gpu` | off | Run on an NVIDIA graphics card |
| `--guess` | `7` | Words to guess ahead when one user is served. `0` turns it off |
| `--threads` | one per core | Processor threads to use. A few more can be faster with many users, but never use all of them on a busy computer |
| `--sleep` | `300` | Seconds without a request before the model leaves memory. The next message loads it again. `0` turns it off |

## Before going online

MojoServe has no password, rate limit or HTTPS. Put a reverse proxy that handles these in front of it.
