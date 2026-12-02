"""Measures how fast this machine runs the models Better Windows Search uses.

Run it with the installed runtime, for example:
    "%LOCALAPPDATA%\\Programs\\Better Windows Search\\runtime\\Scripts\\python.exe" bench.py --out felix.json

Synthetic inputs, so results are comparable between machines. Pass --wav to time
speech-to-text on a real recording (16 kHz is not required; any audio/video works).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import sys
import time

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

WORDS = (
    "the quarterly report shows revenue growth across every region while operating costs fell "
    "as the team moved workloads to cheaper storage and renegotiated vendor contracts lecture "
    "notes cover gradient descent convergence proofs regularisation and the bias variance trade "
    "off with worked examples recipe for lentil soup onions garlic cumin simmer forty minutes "
    "kubernetes deployment yaml json config parse error stack trace python import module"
).split()


def peak_mb() -> float:
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (n, ctypes.c_size_t)
            for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                      "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
        ]

    c = PMC()
    c.cb = ctypes.sizeof(c)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.PeakWorkingSetSize / 2**20)


def text_docs(n: int, chars: int, rng) -> list[tuple[str, str]]:
    out = []
    for i in range(n):
        words, size = [], 0
        while size < chars:
            w = WORDS[rng.integers(len(WORDS))]
            words.append(w)
            size += len(w) + 1
        out.append((f"document {i}.txt", " ".join(words)))
    return out


def images(n: int, rng, w: int = 1600, h: int = 1200):
    from PIL import Image, ImageDraw

    out = []
    for i in range(n):
        base = (rng.random((h // 8, w // 8, 3)) * 255).astype(np.uint8)
        im = Image.fromarray(base).resize((w, h), Image.BILINEAR)
        d = ImageDraw.Draw(im)
        for _ in range(12):
            x, y = int(rng.integers(w)), int(rng.integers(h))
            d.rectangle([x, y, x + int(rng.integers(40, 400)), y + int(rng.integers(40, 300))],
                        fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
        d.text((40, 40), f"invoice {i} total 1,240.00 EGP", fill=(0, 0, 0))
        out.append(im)
    return out


def timed(fn, *a):
    t0 = time.perf_counter()
    r = fn(*a)
    return r, time.perf_counter() - t0


def bench_embedder(device: str, args, rng) -> dict:
    from bws.config import Settings
    from bws.extract import CHUNK_CHARS
    from bws.onnx_embedder import OnnxEmbedder

    s = Settings.load()
    res: dict = {"requested": device}
    e = OnnxEmbedder(s.model, s.dim, device, "all", s.image_detail)
    _, t = timed(e.load)
    res["load_s"] = round(t, 1)
    res["device"] = e.device

    docs = text_docs(args.text, CHUNK_CHARS, rng)
    e.embed_documents(docs[:4])  # warm-up / graph compile
    _, t = timed(e.embed_documents, docs)
    res["text_chunks_per_s"] = round(len(docs) / t, 2)
    res["chunk_chars"] = CHUNK_CHARS

    qs = ["json parse error", "lentil soup recipe", "quarterly revenue report", "kubernetes yaml",
          "gradient descent lecture", "invoice from last month", "photo of a receipt", "python stack trace"]
    e.embed_query("warm up")
    lat = []
    for q in qs:
        _, t = timed(e.embed_query, q)
        lat.append(t * 1000)
    res["query_ms_median"] = round(float(np.median(lat)), 1)
    res["query_ms_max"] = round(float(np.max(lat)), 1)

    ims = images(args.images, rng)
    e.embed_images(ims[:2])
    _, t = timed(e.embed_images, ims)
    res["images_per_s"] = round(len(ims) / t, 2)

    if args.videos:
        clips = [images(8, rng, 1280, 720) for _ in range(args.videos)]
        e.embed_video(clips[:1])
        _, t = timed(e.embed_video, clips)
        res["video_clips_per_s"] = round(len(clips) / t, 3)
        res["video_frames_per_clip"] = 8

    if args.audio:
        clips = [(rng.standard_normal(16_000 * 10) * 0.05).astype(np.float32) for _ in range(args.audio)]
        e.embed_audio(clips[:1])
        _, t = timed(e.embed_audio, clips)
        res["audio_10s_clips_per_s"] = round(len(clips) / t, 2)

    e.unload()
    res["peak_working_set_mb"] = peak_mb()
    return res


def bench_whisper(model: str, wav: str) -> dict:
    from bws.voice import RATE, Transcriber, load_audio

    audio = load_audio(wav, limit_s=600)
    tr = Transcriber(model)
    _, load_s = timed(tr.load)
    tr.transcribe(audio[: RATE * 5])  # warm-up
    (text, lang), t = timed(tr.transcribe, audio)
    secs = len(audio) / RATE
    out = {"model": model, "device": tr.device, "load_s": round(load_s, 1), "audio_s": round(secs, 1),
           "transcribe_s": round(t, 1), "x_realtime": round(secs / t, 1), "language": lang,
           "text_start": text[:300]}
    tr.unload()
    return out


def machine() -> dict:
    import subprocess

    def ps(cmd):
        try:
            return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                                  timeout=60).stdout.strip()
        except Exception as e:
            return f"error: {e}"

    import onnxruntime as ort

    return {
        "cpu": ps("(Get-CimInstance Win32_Processor | Select -First 1).Name"),
        "cores_threads": ps("$p=Get-CimInstance Win32_Processor; \"$($p.NumberOfCores)/$($p.NumberOfLogicalProcessors)\""),
        "ram_gb": ps("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"),
        "gpus": ps("(Get-CimInstance Win32_VideoController | % { \"$($_.Name) [$($_.DriverVersion)]\" }) -join '; '"),
        "power": ps("(Get-CimInstance -Namespace root/cimv2 Win32_Battery | Select -First 1).BatteryStatus"),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "onnxruntime": ort.__version__,
        "providers": ort.get_available_providers(),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--devices", default="dml,cpu", help="comma list of dml, cpu, auto")
    p.add_argument("--text", type=int, default=64)
    p.add_argument("--images", type=int, default=16)
    p.add_argument("--videos", type=int, default=2)
    p.add_argument("--audio", type=int, default=4)
    p.add_argument("--wav", default="", help="a speech recording for the speech-to-text timing")
    p.add_argument("--whisper", default="small,turbo")
    p.add_argument("--out", default="bench.json")
    args = p.parse_args()

    rng = np.random.default_rng(0)
    report: dict = {"machine": machine(), "embedder": [], "whisper": []}
    print(json.dumps(report["machine"], indent=2), flush=True)
    for dev in [d.strip() for d in args.devices.split(",") if d.strip()]:
        try:
            r = bench_embedder(dev, args, rng)
        except Exception as e:
            r = {"requested": dev, "error": f"{type(e).__name__}: {e}"[:500]}
        print(json.dumps(r), flush=True)
        report["embedder"].append(r)
    if args.wav:
        for m in [m.strip() for m in args.whisper.split(",") if m.strip()]:
            try:
                r = bench_whisper(m, args.wav)
            except Exception as e:
                r = {"model": m, "error": f"{type(e).__name__}: {e}"[:500]}
            print(json.dumps(r, ensure_ascii=False), flush=True)
            report["whisper"].append(r)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
