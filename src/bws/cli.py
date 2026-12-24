"""Command line: `bws` opens the search popup; subcommands run things headless."""

from __future__ import annotations

import argparse
import os
import sys
import time


def _engine(console_log: bool = False):
    from bws.engine import Engine, setup_logging

    setup_logging(console=console_log)
    return Engine()


def cmd_app(args) -> int:
    from bws.ui import run

    return run(show_on_start=not args.background)


def cmd_index(args) -> int:
    """Scan and embed until everything is indexed, printing progress."""
    eng = _engine(console_log=args.verbose)
    eng.s.pause_when_fullscreen = False
    eng.start(watch=False, embed=not args.names_only, warm=False, extras=False)
    t0 = time.time()
    try:
        while True:
            time.sleep(2)
            st = eng.status()
            done = not st.scanning and (args.names_only or not st.pending)
            line = f"[{time.time() - t0:6.0f}s] {st.text}"
            print(line.ljust(100), end="\n" if args.verbose or done else "\r", flush=True)
            if done or (args.minutes and time.time() - t0 > args.minutes * 60):
                break
    except KeyboardInterrupt:
        print("\ninterrupted")
    eng.stop()
    s = eng.store.stats()
    print(f"\n{s['files']:,} files listed, {s['done']:,} with content indexed, "
          f"{s['chunks']:,} embeddings, {s['pending']:,} waiting, {s['failed']:,} failed")
    return 0


def cmd_search(args) -> int:
    from bws.search import describe, pretty_dir

    eng = _engine()
    kinds = set(args.kind) if args.kind else None
    eng.all_files.reload()
    if not args.no_semantic:
        eng.load_search_model()
    t0 = time.perf_counter()
    results = eng.search(" ".join(args.query), kinds, semantic=not args.no_semantic)
    ms = (time.perf_counter() - t0) * 1000
    for r in results[: args.n]:
        where = describe(r)
        print(f"{r.score:.2f}  {r.why:<7}  {r.name}" + (f"  [{where}]" if where else ""))
        print(f"               {pretty_dir(r.dir)}")
        if r.snippet and args.snippets:
            print(f"               {r.snippet[:200]}")
    print(f"\n{len(results)} results in {ms:.0f} ms (includes model load on first run)")
    return 0


def cmd_status(args) -> int:
    from bws.config import data_dir

    eng = _engine()
    s = eng.store.stats()
    print(f"index:      {data_dir()}")
    print(f"roots:      {', '.join(eng.roots)}")
    print(f"files:      {s['files']:,}")
    print(f"indexed:    {s['done']:,} files, {s['chunks']:,} embeddings")
    print(f"waiting:    {s['pending']:,}  {s['pending_kinds'] or ''}")
    print(f"failed:     {s['failed']:,}")
    return 0


def cmd_why(args) -> int:
    import os

    eng = _engine()
    verdict, where = eng.clf.explain(args.path)
    path = os.path.abspath(args.path)
    if verdict.skip:
        print(f"{path}\n  not indexed: {verdict.rule}" + (f" ({verdict.detail})" if verdict.detail else ""))
        if os.path.normcase(where) != os.path.normcase(path):
            print(f"  decided at:  {where}")
        print("  To index it anyway, add the folder to \"include\" in settings.json.")
    else:
        print(f"{path}\n  indexed")
    return 0


def cmd_autostart(args) -> int:
    from bws import winutil

    winutil.set_autostart(args.state == "on")
    print("start with Windows:", "on" if winutil.autostart_enabled() else "off")
    return 0


def cmd_engine(args) -> int:
    from bws.service import run_engine

    return run_engine()


def cmd_keyhook(args) -> int:
    from bws import keyhook

    return keyhook.run(args.mode, accept_injected=bool(os.environ.get("BWS_KEYHOOK_TEST")))


def cmd_takeover(args) -> int:
    from bws.config import Settings

    s = Settings.load()
    s.takeover = "" if args.state == "off" else args.state
    s.save()
    print("open search with:", args.state, "(takes effect the next time the app starts)")
    return 0


def cmd_transcribe(args) -> int:
    """Speech in an audio or video file -> text, with the voice-search model."""
    from bws.config import Settings
    from bws.engine import setup_logging
    from bws.voice import RATE, Transcriber, load_audio

    setup_logging()
    s = Settings.load()
    audio = load_audio(args.file, args.seconds)
    tr = Transcriber(args.model or s.voice_model, args.language if args.language is not None else s.voice_language)
    tr.load()
    t0 = time.perf_counter()
    text, lang = tr.transcribe(audio)
    took = time.perf_counter() - t0
    print(text)
    secs = len(audio) / RATE
    print()
    print(f"[{lang}] {secs:.0f}s of audio in {took:.1f}s on {tr.device} ({secs / max(took, 1e-6):.0f}x real time)")
    return 0


def cmd_quit(args) -> int:
    """Asks a running copy of the app to close (used by the uninstaller)."""
    import getpass

    try:
        with open("\\\\.\\pipe\\BetterWindowsSearch-" + getpass.getuser(), "wb") as pipe:
            pipe.write(b"quit")
    except OSError:
        print("not running")
        return 0
    time.sleep(1.5)
    return 0


def cmd_allfiles(args) -> int:
    from pathlib import Path

    from bws import allfiles, winutil
    from bws.config import data_dir
    from bws.engine import setup_logging

    data = Path(args.data_dir) if args.data_dir else data_dir()
    if args.action in ("helper", "install", "uninstall"):
        # These run as administrator, possibly under another account: keep the log
        # and the snapshots in the folder the app told us about.
        os.environ["BWS_DATA_DIR"] = str(data)
        setup_logging()
        if args.action == "helper":
            return allfiles.run_helper(data)
        if args.action == "install":
            ok = allfiles.install_task(data, args.user or allfiles.current_user())
            if ok:
                allfiles.run_helper(data)
        else:
            ok = allfiles.uninstall_task()
        return 0 if ok else 1
    if args.action in ("on", "off"):
        want = args.action == "on"
        if winutil.is_elevated():
            ok = allfiles.install_task(data, allfiles.current_user()) if want else allfiles.uninstall_task()
        else:
            ok = allfiles.request_task(want, data)
            print("Windows is asking for administrator approval." if ok else "Not approved.")
        return 0 if ok else 1
    if args.action == "refresh":
        if allfiles.task_installed():
            print("asked the administrator helper to refresh" if allfiles.run_task() else "could not start the helper")
        else:
            for root in allfiles.real_drives():
                t0 = time.time()
                snap = allfiles.build_by_walking(data, root)
                print(f"{root}  {allfiles.read_meta(snap)['count']:,} names in {time.time() - t0:.0f}s")
        return 0
    print("administrator helper:", "installed" if allfiles.task_installed() else "not installed")
    for root in allfiles.real_drives():
        meta = allfiles.read_meta(allfiles.latest_snapshot(allfiles.drive_dir(data, root)))
        if meta:
            age = (time.time() - meta.get("checked", 0)) / 60
            print(f"{root}  {meta['count']:>10,} names  via {meta['source']:<4}  checked {age:.0f} min ago")
        else:
            print(f"{root}  not listed yet")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bws", description="Better Windows Search")
    sub = p.add_subparsers(dest="cmd")

    a = sub.add_parser("app", help="run the search popup and background indexer (default)")
    a.add_argument("--background", action="store_true", help="start in the tray without showing the popup")
    a.set_defaults(fn=cmd_app)

    i = sub.add_parser("index", help="index everything without the UI and exit when done")
    i.add_argument("--names-only", action="store_true", help="only list files, skip content embedding")
    i.add_argument("--minutes", type=float, default=0, help="stop after this many minutes")
    i.add_argument("-v", "--verbose", action="store_true")
    i.set_defaults(fn=cmd_index)

    s = sub.add_parser("search", help="search from the terminal")
    s.add_argument("query", nargs="+")
    s.add_argument("-n", type=int, default=10)
    s.add_argument("--kind", action="append", help="folder, text, code, doc, image, audio or video")
    s.add_argument("--no-semantic", action="store_true")
    s.add_argument("--snippets", action="store_true")
    s.set_defaults(fn=cmd_search)

    sub.add_parser("status", help="show index statistics").set_defaults(fn=cmd_status)

    w = sub.add_parser("why", help="explain why a path is or is not indexed")
    w.add_argument("path")
    w.set_defaults(fn=cmd_why)

    al = sub.add_parser("allfiles", help="the list of every file name on disk (on/off = administrator helper)")
    al.add_argument("action", nargs="?", default="status",
                    choices=["status", "refresh", "on", "off", "helper", "install", "uninstall"])
    al.add_argument("--data-dir")
    al.add_argument("--user")
    al.set_defaults(fn=cmd_allfiles)

    tk = sub.add_parser("takeover", help="also open search with Win+S or the Windows key")
    tk.add_argument("state", choices=["off", "win+s", "win"])
    tk.set_defaults(fn=cmd_takeover)

    sub.add_parser("engine").set_defaults(fn=cmd_engine)  # internal: the window's engine process
    kh = sub.add_parser("keyhook")  # internal: the keyboard-hook helper process
    kh.add_argument("--mode", required=True)
    kh.set_defaults(fn=cmd_keyhook)

    sub.add_parser("quit", help="close the running app").set_defaults(fn=cmd_quit)

    tr = sub.add_parser("transcribe", help="turn the speech in an audio or video file into text")
    tr.add_argument("file")
    tr.add_argument("--seconds", type=float, default=0, help="only the first N seconds")
    tr.add_argument("--model", help="turbo, small, or a CTranslate2 Whisper model on Hugging Face")
    tr.add_argument("--language", help="language code such as en or ar; default: detect")
    tr.set_defaults(fn=cmd_transcribe)

    au = sub.add_parser("autostart", help="start with Windows")
    au.add_argument("state", choices=["on", "off"])
    au.set_defaults(fn=cmd_autostart)
    return p


def main(argv: list[str] | None = None) -> int:
    # Under pythonw there is no console; libraries that print would crash.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    if not getattr(args, "fn", None):
        args = build_parser().parse_args(["app"] + (argv or sys.argv[1:]))
    return args.fn(args)


def main_gui() -> int:
    return main(["app"] + sys.argv[1:])
