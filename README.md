# Better Windows Search

Find your files by what they are about, not just what they are called.

Press **Alt+Space**, type, and get one ranked list that mixes three kinds of match:

| Match | What it finds | Example |
|---|---|---|
| **Name** | Files and folders by name, instantly, including partial names | `budget`, `IMG_20`, `review q3` |
| **Inside** | Documents containing the words you typed | `kubernetes migration` |
| **Meaning** | Documents, photos, audio and video that are about what you described | `photo of a dog on the beach`, `letter from the landlord about the boiler` |

Everything runs on your machine. Nothing is uploaded.

## How it works

- **No setup.** It indexes every fixed drive and works out for itself what is worth
  indexing. Windows, installed programs and games, package caches, build output, `.git`
  folders and anything `.gitignore`d are skipped. Documents, photos, music, video and
  source code are kept. See [what gets indexed](#what-gets-indexed).
- **Useful within seconds.** Filename search works as soon as the first scan passes a
  folder. Content is embedded in the background, your personal folders and newest files
  first.
- **Stays current.** File changes are picked up within a couple of seconds, with a full
  rescan every few hours as a safety net.
- **Stays out of the way.** Indexing runs at background priority, pauses while a game or
  fullscreen app is running and on battery, and unloads the model from the GPU when
  there is nothing left to do.

Search uses [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2), which
maps text, images, audio and video into one vector space, so a text query can match any
of them.

## Install

Requires Windows 10 or 11 and Python 3.11+. An NVIDIA GPU makes indexing much faster but
is not required.

```powershell
git clone https://github.com/MazenSakr/Better-Windows-Search
cd Better-Windows-Search
python -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU
.venv\Scripts\pip install -e .
```

Skip the `torch` line on a machine without an NVIDIA GPU. The model (about 1.5 GB) is
downloaded the first time the app runs.

## Use

```powershell
.venv\Scripts\bws-app          # search popup + tray icon + background indexer
```

Tick **Start with Windows** in the tray menu and you never need to launch it again.

| Key | Action |
|---|---|
| Alt+Space | Open or close search (falls back to Ctrl+Alt+Space if another app owns it) |
| ↑ ↓ | Move through results |
| Enter | Open the file |
| Ctrl+Enter | Show it in Explorer |
| Ctrl+C | Copy its path |
| Tab | Cycle the filter: All, Documents, Images, Audio, Video, Code, Folders |
| Esc | Clear, then close |

You can also narrow a search by typing `ext:pdf` or `kind:image` in the query.

### Command line

```powershell
bws search "tenancy agreement" --snippets   # search from a terminal
bws status                                  # what is indexed, what is waiting
bws why "D:\Games\Something\readme.txt"     # explain why a path is or is not indexed
bws index                                   # index without the UI, exit when done
bws autostart on
```

## What gets indexed

Every folder is judged twice: by its name before it is opened, and by what is directly
inside it. A skipped folder takes everything below it with it.

| Skipped | How it is recognised |
|---|---|
| Windows and system folders | `Windows`, `Program Files`, `ProgramData`, `$Recycle.Bin`, anything hidden |
| App state | `AppData`, any folder starting with a dot, caches |
| Installed programs and games | An `.exe` next to DLLs or game data, uninstallers, Steam/Epic/GOG/Unity/Electron marker files, `bin`/`lib`/`share` trees |
| Package and build output | `node_modules`, virtual environments, `site-packages`; `build`, `dist`, `target`, `bin`, `obj` inside a software project |
| Version control | `.git` and friends, plus anything the repository's `.gitignore` excludes |
| Machine data | Folders that are mostly `.dll`/`.pak`/`.bin`-style files or hash-named cache files |

Your Documents, Desktop, Downloads, Pictures, Music and Videos folders are never
second-guessed, so a stray installer in Downloads does not hide the PDFs next to it.
A skipped program or game folder is still findable by its own name.

If it gets something wrong, `bws why <path>` names the rule, and `settings.json` (tray
menu, **Open settings file**) takes `include` and `exclude` lists to override it.

| Content | Formats | What is embedded |
|---|---|---|
| Documents | PDF, Word, PowerPoint, Excel, OpenDocument, EPUB, RTF | Text in overlapping chunks, with page or slide numbers. Scanned PDFs are embedded as images |
| Text and code | Markdown, plain text, HTML, CSV, notebooks, most source languages | Text chunks |
| Images | JPEG, PNG, WebP, HEIC, GIF, TIFF, BMP, AVIF | The picture itself |
| Audio | MP3, FLAC, WAV, M4A, OGG, Opus and more | Up to six 30-second windows spread over the track, plus artist/title tags |
| Video | MP4, MKV, MOV, AVI, WebM and more | Keyframes grouped into up to 24 segments, each with a timestamp |

Files that only exist in the cloud are listed by name but never downloaded: OneDrive
placeholders, and everything on a streaming drive such as Google Drive's `G:`. Set
`index_cloud_drive_contents` to change that for streaming drives.

Logs, JSON, XML, YAML and config files are also name-only. Read as text they are noise
that crowds real documents out of the results.

## Settings

`%LOCALAPPDATA%\BetterWindowsSearch\settings.json`. The index (`index.db`) and log
(`bws.log`) live in the same folder; delete the folder to start over.

| Setting | Default | Meaning |
|---|---|---|
| `roots` | `[]` | Folders to index. Empty means every fixed drive |
| `include` / `exclude` | `[]` | Folders to always or never index |
| `hotkey` | `alt+space` | Global shortcut |
| `index_images`, `index_audio`, `index_video`, `index_code` | `true` | Turn a content type off |
| `image_detail` | `balanced` | `fast`, `balanced` or `high`. Higher reads small details and text in pictures better and indexes more slowly |
| `index_cloud_drive_contents` | `false` | Read files on streaming cloud drives (downloads each one once) |
| `pause_when_fullscreen`, `pause_on_battery` | `true` | When indexing backs off |
| `rescan_hours` | `6` | Interval between full rescans |
| `dim` | `256` | Stored embedding size. Changing it re-embeds everything |
| `device` | `auto` | `cuda` or `cpu` to force one |

## Development

```powershell
.venv\Scripts\pip install -e .[dev]
.venv\Scripts\pytest
```

The tests use a small deterministic stand-in for the model, so they run in seconds
without a GPU. Design decisions are recorded in [docs/decisions.md](docs/decisions.md).

Linux support is planned; the indexing and search core is platform-neutral and the
Windows-specific calls are isolated in `src/bws/winutil.py`.
