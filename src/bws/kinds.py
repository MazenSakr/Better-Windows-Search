"""Maps file extensions to the kind of content we can understand."""

from __future__ import annotations

FOLDER = "folder"
TEXT = "text"
CODE = "code"
DOC = "doc"
IMAGE = "image"
AUDIO = "audio"
VIDEO = "video"
OTHER = "other"

# Small integer codes used in the in-memory vector index.
KIND_CODES = {FOLDER: 0, TEXT: 1, CODE: 2, DOC: 3, IMAGE: 4, AUDIO: 5, VIDEO: 6, OTHER: 7}

TEXT_EXT = frozenset(
    "txt md markdown rst org tex csv tsv html htm srt vtt text adoc".split()
)
CODE_EXT = frozenset(
    "py pyw ipynb js mjs cjs jsx ts tsx c h cc cpp cxx hpp hh cs java kt kts go rs rb php "
    "swift m mm scala lua pl r jl dart sh bash zsh ps1 psm1 bat cmd sql vue svelte css scss "
    "less gradle cmake asm s vb fs fsx hs erl ex exs clj lisp zig nim tf proto graphql".split()
)
DOC_EXT = frozenset("pdf docx docm pptx pptm xlsx xlsm odt odp ods rtf epub".split())
IMAGE_EXT = frozenset("jpg jpeg png webp bmp gif tif tiff heic heif avif jfif".split())
AUDIO_EXT = frozenset("mp3 wav flac m4a aac ogg oga opus wma aiff aif".split())
VIDEO_EXT = frozenset("mp4 mkv mov avi webm wmv m4v mpg mpeg flv ts m2ts 3gp".split())

# Tables: the header and first rows say what the file is about; the rest is data.
# (Logs, JSON, XML and YAML are findable by name only: as text they are noise that
# crowds real documents out of the results.)
DATA_TEXT_EXT = frozenset("csv tsv".split())


def ext_of(name: str) -> str:
    dot = name.rfind(".")
    if dot <= 0:
        return ""
    return name[dot + 1 :].lower()


def kind_of(ext: str) -> str:
    # ".ts" is both TypeScript and MPEG transport stream; size decides later in the indexer.
    if ext in CODE_EXT:
        return CODE
    if ext in TEXT_EXT:
        return TEXT
    if ext in DOC_EXT:
        return DOC
    if ext in IMAGE_EXT:
        return IMAGE
    if ext in AUDIO_EXT:
        return AUDIO
    if ext in VIDEO_EXT:
        return VIDEO
    return OTHER


EMBEDDABLE = frozenset({TEXT, CODE, DOC, IMAGE, AUDIO, VIDEO})
