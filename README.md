# Better Windows Search

Find your files by what they are about, not just what they are called.

Press **Alt+Space**, type, and get one ranked list that mixes three kinds of match:

| Match | What it finds | Example |
|---|---|---|
| **Name** | Files and folders by name, instantly, including partial names | `budget`, `IMG_20`, `review q3` |
| **Inside** | Documents containing the words you typed | `kubernetes migration` |
| **Meaning** | Documents, photos, audio and video that are about what you described | `photo of a dog on the beach`, `letter from the landlord about the boiler` |

It also launches apps, Windows settings pages and Control Panel tasks, and finds any file
on any disk by name, so it can stand in for the Start menu's search box. Above the search
bar it shows the time and date, and your battery, volume and network.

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
- **Never freezes the search box.** The window runs in its own process. Name and
  in-document matches show as you type, and matches by meaning join them a moment later,
  however busy the indexer is.
- **Stays out of the way.** Indexing runs at background priority, pauses while a game or
  fullscreen app is running and on battery, and unloads the model from the GPU when
  there is nothing left to do.

Search uses [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2), which
maps text, images, audio and video into one vector space, so a text query can match any
of them.

## Install

Requires Windows 10 or 11. It runs on any machine; what differs is indexing speed.

| Hardware | How the model runs | Install size |
|---|---|---|
| NVIDIA card | PyTorch with CUDA (fastest) | about 3.5 GB |
| AMD or Intel graphics, integrated or not | ONNX Runtime with DirectML, on any DirectX 12 adapter | about 0.5 GB |
| No usable graphics adapter | ONNX Runtime on the processor | about 0.5 GB |

The app picks for itself. Without an NVIDIA card it tries the graphics adapter on full-size
batches of text and images, times it against the processor once and keeps the faster. Some
integrated adapters (a Radeon Vega 8, for one) hang on full batches; those get the processor,
and if an adapter fails later the app switches to the processor by itself. To make it
choose again, delete `onnx-device.json` in the data folder, or set `device`.

**Installer.** Run `BetterWindowsSearch-Setup-<version>.exe`. It is small (about 12 MB)
and downloads Python and the libraries during installation, including PyTorch only when
there is an NVIDIA card to use it. Choose "all users" unless you have a reason not to:
see [installed copy or source checkout](#installed-copy-or-source-checkout). To build
it yourself, install [Inno Setup 6](https://jrsoftware.org/isinfo.php) and run
`installer\build.ps1`.

**From source** (Python 3.11+):

```powershell
git clone https://github.com/MazenSakr/Better-Windows-Search
cd Better-Windows-Search
python -m venv .venv
.venv\Scripts\pip install -e .
# NVIDIA card only:
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -e .[torch]
```

The model (0.5 to 1.5 GB depending on the hardware) is downloaded the first time the
app runs.

## Use

```powershell
.venv\Scripts\bws-app          # search popup + tray icon + background indexer
```

Tick **Start with Windows** in the tray menu and you never need to launch it again.

| Key | Action |
|---|---|
| Alt+Space | Open or close search (falls back to Ctrl+Alt+Space if another app owns it) |
| Win+S, or the Windows key | The same, if turned on under **Open search with** in the tray menu |
| ↑ ↓ | Move through results |
| Enter | Open the file, app or settings page. If nothing was found, search the web for it in your default browser |
| Shift+Enter | Search the web for it even when there are results |
| Ctrl+Enter | Show it in Explorer |
| Ctrl+C | Copy its path |
| Tab | Cycle the filter: All, Apps, Documents, Images, Audio, Video, Code, Folders |
| Ctrl+M, or the microphone button | Say the search instead of typing it |
| Esc | Clear, then close |

You can also narrow a search by typing `ext:pdf` or `kind:image` in the query.

The row above the search bar shows the time and date, then the network (Wi-Fi name and
signal, Ethernet, "no internet" or offline), the volume (or Muted) and, on a laptop, the
battery percentage and whether it is charging. Each one opens its Settings page when
clicked. Low battery and lost connections turn amber. On Windows 11 24H2 and later the
Wi-Fi name only shows if **Let desktop apps access your location** is on, because
Windows treats network names as location; it reads just "Wi-Fi" otherwise.

A web address such as `github.com` or `www.example.org/page` that matches nothing on the
PC opens directly instead of being searched for. File names like `report.pdf` are
searched for. The search page is Google; set `web_search` to use another.

### Voice search

Press Ctrl+M or the microphone button and say what you are looking for, in any language
the speech model knows (Arabic and English included; it detects which). Recording stops
when you stop talking, the words appear in the box, and the search runs as if you had
typed them. Speech is transcribed on your machine by Whisper: large-v3-turbo (1.6 GB) on
an NVIDIA card, the small model (0.5 GB) elsewhere, downloaded on first use. `bws transcribe <file>` runs the same
model over any audio or video file.

### Replacing the Start menu's search

- **Apps and settings.** Installed apps (classic and Store), about 120 Windows settings
  pages, and Control Panel show up above files. `chr` finds Chrome, `vsc` finds Visual
  Studio Code, `wallpaper` finds the Background settings page. What you launch most floats up.
- **Inside Control Panel.** Every applet and every task from Control Panel's "All Tasks"
  list that applies to your PC (about 200), in your Windows language and with the keywords
  Windows itself uses. `environment variables`, `uninstall a program` or `credential`
  open the right dialog directly. Tasks that need an administrator show the usual UAC
  prompt. A Settings page ranks above a Control Panel item that matches as well.
- **Every file by name.** Besides the index, the app keeps a plain list of every file
  name on every disk, so `kernel32.dll` or a file inside a game folder can still be found
  by name. These rank just below indexed files. By default the list is rebuilt once a day
  by walking the disks, which takes a couple of minutes per drive in the background.
- **Faster file list (optional).** Tick **Read file names as administrator** in the tray
  menu and the list is read straight from the NTFS file table every 15 minutes instead,
  the way the Everything tool does it. Windows asks for administrator approval once. This
  registers a scheduled task that runs a small helper with administrator rights; if the
  app is installed somewhere your account can write to without those rights (a source
  checkout, or a "just for me" install), any program running as you could change that
  helper, so prefer an "all users" install before turning this on.
- **Win+S or the Windows key.** Choose one under **Open search with** in the tray menu.
  Other Windows-key shortcuts (Win+E, Win+D, Win+Shift+S...) keep working, fullscreen
  games are left alone, and Ctrl+Esc still opens the Start menu.

The search box inside File Explorer and the Start menu itself cannot be replaced; Windows
has no supported way to plug another engine into them.

### Installed copy or source checkout

| | Installed for all users | Installed "just for me" | Source checkout |
|---|---|---|---|
| Windows key and Win+S open search | On | On | Off until you choose it |
| File names read from the NTFS file table | On | Off (walks the disks instead) | Off until you choose it |

The file-table reader runs with administrator rights, so it is only switched on by
default where the app's own files cannot be changed without those rights: an all-users
install lives in Program Files. The Windows key is taken by default only in installed
copies, so that running the code from a checkout never changes how the keyboard behaves.
Everything can be changed from the tray menu either way.

### Command line

```powershell
bws search "tenancy agreement" --snippets   # search from a terminal
bws status                                  # what is indexed, what is waiting
bws why "D:\Games\Something\readme.txt"     # explain why a path is or is not indexed
bws index                                   # index without the UI, exit when done
bws autostart on
bws takeover win+s                          # or: win, off
bws allfiles                                # state of the every-file-name list
bws allfiles on                             # switch to the administrator helper (off to undo)
bws transcribe "lecture 3.mp4"              # speech in a file to text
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

`%LOCALAPPDATA%\BetterWindowsSearch\settings.json`. The index (`index.db`) and logs
(`bws.log` for indexing, `bws-ui.log` for the search window) live in the same folder; delete
the folder to start over.

| Setting | Default | Meaning |
|---|---|---|
| `roots` | `[]` | Folders to index. Empty means every fixed drive |
| `include` / `exclude` | `[]` | Folders to always or never index |
| `hotkey` | `alt+space` | Global shortcut |
| `takeover` | `win` installed, `""` from source | `win+s` or `win` to also open search with those keys |
| `voice_search` | `true` | The microphone button and Ctrl+M |
| `voice_model` | `auto` | `auto` (turbo on an NVIDIA card, small otherwise), `turbo`, `small` (worse at Arabic), or a CTranslate2 Whisper model on Hugging Face |
| `voice_language` | `""` | A language code such as `ar` or `en` to skip detection |
| `launch_apps` | `true` | Offer apps, settings pages and Control Panel in the results |
| `show_system_status` | `true` | Battery, volume and network next to the clock |
| `web_search` | `https://www.google.com/search?q={query}` | Where Enter on a search with no results (or Shift+Enter on any search) goes, in the default browser. `{query}` is replaced by the search, for example `https://www.bing.com/search?q={query}` or `https://duckduckgo.com/?q={query}`. `""` turns it off |
| `all_files` | `true` | Keep the list of every file name on every disk |
| `index_images`, `index_audio`, `index_video`, `index_code` | `true` | Turn a content type off |
| `image_detail` | `balanced` | `fast`, `balanced` or `high`. Higher reads small details and text in pictures better and indexes more slowly. On a laptop without a graphics card, `fast` indexes images about twice as fast, but changes about a third of the top results |
| `index_cloud_drive_contents` | `false` | Read files on streaming cloud drives (downloads each one once) |
| `pause_when_fullscreen`, `pause_on_battery` | `true` | When indexing backs off |
| `rescan_hours` | `6` | Interval between full rescans |
| `dim` | `256` | Stored embedding size. Changing it re-embeds everything |
| `device` | `auto` | Force one: `cuda` (PyTorch), `dml` or `dml:<adapter number>` (DirectML), `cpu` |

## Development

```powershell
.venv\Scripts\pip install -e .[dev]
.venv\Scripts\pytest
```

The tests use a small deterministic stand-in for the model, so they run in seconds
without a GPU. Design decisions are recorded in [docs/decisions.md](docs/decisions.md).

Linux support is planned; the indexing and search core is platform-neutral and the
Windows-specific calls are isolated in `src/bws/winutil.py`.
