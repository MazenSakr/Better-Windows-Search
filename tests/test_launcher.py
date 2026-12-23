import struct

from conftest import write

from bws import allfiles
from bws.apps import APP, SETTING, Entry, Launcher, match_score, setting_entries
from bws.keyhook import VK_LWIN, VK_S, Decision, TapDetector
from bws.search import Searcher, parse_query
from bws.store import Store

# --- apps and settings -------------------------------------------------------


def app(name):
    return Entry(name, "shell:AppsFolder\\" + name, APP)


def test_app_matching_prefers_what_a_launcher_user_means():
    chrome, remote = app("Google Chrome"), app("Chrome Remote Desktop")
    assert match_score("chr", chrome) > match_score("chr", remote) > 0  # shorter name wins a tie
    assert match_score("vsc", app("Visual Studio Code")) > 0  # initials
    assert match_score("studio code", app("Visual Studio Code")) > 0
    assert match_score("xyz", chrome) == 0
    assert match_score("", chrome) == 0
    # A full name beats a prefix beats a substring.
    assert match_score("steam", app("Steam")) > match_score("ste", app("Steam")) > match_score("eam", app("Steam"))


def test_settings_match_by_title_and_related_words():
    by_title = {e.name: e for e in setting_entries()}
    assert match_score("wifi", by_title["Wi-Fi"]) > 1.0  # punctuation in the title is ignored
    assert 0 < match_score("wallpaper", by_title["Background"]) < match_score("background", by_title["Background"])
    assert all(e.kind == SETTING and e.target.startswith("ms-settings:") for e in by_title.values())


def test_launcher_learns_from_use(tmp_path):
    lau = Launcher(tmp_path)
    lau._apps = [app("Notepad"), app("Notepad++")]
    assert [e.name for _, e in lau.find("note")] == ["Notepad", "Notepad++"]
    for _ in range(4):
        lau.record_launch("shell:AppsFolder\\Notepad++")
    assert [e.name for _, e in lau.find("note")][0] == "Notepad++"
    assert Launcher(tmp_path)._usage["shell:AppsFolder\\Notepad++"] == 4  # remembered across restarts
    assert lau.find("note", kinds={"image"}) == []
    hits = lau.find("display", kinds={SETTING})
    assert hits[0][1].name == "Display" and {e.kind for _, e in hits} == {SETTING}


def test_apps_rank_above_files_in_search(tmp_path):
    store = Store(tmp_path / "i.db", 64, "fake")
    s = Searcher(store)
    lau = Launcher(tmp_path)
    lau._apps = [app("Google Chrome")]
    s.launcher = lau
    top = s.search("chrome", semantic=False)[0]
    assert (top.kind, top.name, top.why) == (APP, "Google Chrome", APP)
    assert s.names("chrome")[0].kind == APP
    assert s.search("chrome ext:pdf", semantic=False) == []  # a file filter rules apps out


# --- the list of every file name ---------------------------------------------


def make_tree(root):
    write(root / "Program" / "bin" / "Engine.DLL", "x")
    write(root / "Program" / "bin" / "engine_helper.exe", "x")
    write(root / "Program" / "docs" / "Read Me.txt", "x")
    write(root / "notes" / "ÉCOLE plan.md", "x")
    write(root / "notes" / "engine.txt", "x")


def index_for(tmp_path):
    tree = tmp_path / "disk"
    make_tree(tree)
    data = tmp_path / "data"
    allfiles.write_snapshot(
        allfiles.drive_dir(data, "X:\\"), allfiles.walk_records(str(tree)), 0, {"root": str(tree) + "\\", "source": "walk"}
    )
    ni = allfiles.NameIndex(data)
    ni.reload()
    return ni, tree


def names(ni, text, **kw):
    return [h.name for h in ni.search(parse_query(text), **kw)]


def test_name_index_finds_files_anywhere(tmp_path):
    ni, tree = index_for(tmp_path)
    assert ni.count == 9  # 5 files + 4 folders
    got = names(ni, "engine")
    assert set(got[:2]) == {"engine.txt", "Engine.DLL"} and got[2] == "engine_helper.exe"  # exact stems first
    assert names(ni, "read me") == ["Read Me.txt"]
    assert names(ni, "école") == ["ÉCOLE plan.md"]  # case-insensitive beyond ASCII
    assert names(ni, "helper bin") == ["engine_helper.exe"]  # a word may match a parent folder
    assert names(ni, "engine ext:dll") == ["Engine.DLL"]
    assert names(ni, "program kind:folder") == ["Program"]
    assert names(ni, "zzz") == [] and names(ni, "e") == []
    hit = ni.search(parse_query("engine.dll"))[0]
    assert hit.path == str(tree / "Program" / "bin" / "Engine.DLL") and hit.size == 1


def test_name_index_drops_deleted_files_and_reloads(tmp_path):
    ni, tree = index_for(tmp_path)
    (tree / "notes" / "engine.txt").unlink()
    assert "engine.txt" not in names(ni, "engine")
    write(tree / "notes" / "brand new.txt", "x")
    allfiles.write_snapshot(
        allfiles.drive_dir(ni.data_dir, "X:\\"), allfiles.walk_records(str(tree)), 0,
        {"root": str(tree) + "\\", "source": "walk"},
    )
    ni.reload()
    assert names(ni, "brand new") == ["brand new.txt"]


def test_unindexed_files_join_search_below_indexed_ones(tmp_path):
    ni, tree = index_for(tmp_path)
    store = Store(tmp_path / "i.db", 64, "fake")
    s = Searcher(store)
    s.all_files = ni
    got = s.search("engine.dll", semantic=False)
    assert [r.name for r in got] == ["Engine.DLL"]
    assert got[0].why == "name" and got[0].score < 1.0 and got[0].file_id < 0
    assert s.names("engine.dll") == []  # the per-keystroke pass stays on the fast index


def usn_record(ref, parent, name, directory=False):
    raw = name.encode("utf-16-le")
    length = (60 + len(raw) + 7) & ~7
    head = struct.pack("<IHHQQqqIIIIHH", length, 2, 0, ref, parent, 0, 0, 0, 0, 0, 0x10 if directory else 0x20, len(raw), 60)
    return (head + raw).ljust(length, b"\0")


def test_file_table_records_become_a_searchable_snapshot(tmp_path):
    seq = 7 << 48  # NTFS puts a reuse counter in the top 16 bits; it must be ignored
    buf = struct.pack("<Q", 1234) + b"".join([
        usn_record(seq | 5, seq | 5, ".", True),
        usn_record(seq | 40, 5, "Games", True),
        usn_record(41, seq | 40, "Doom", True),
        usn_record(42, 41, "doom.wad"),
        usn_record(43, 999, "orphan.bin"),
    ])
    next_ref, recs = allfiles.parse_usn_buffer(buf, len(buf))
    assert next_ref == 1234
    assert recs[3] == (42, 41, False, "doom.wad") and recs[1] == (40, 5, True, "Games")

    snap = allfiles.write_snapshot(tmp_path / "Q", recs, allfiles.MFT_ROOT, {"root": "Q:\\", "source": "mft"})
    vol = allfiles.Volume(snap)
    assert vol.count == 4  # the root record itself is not an entry
    i = vol.find(b"doom.wad", 10, float("inf"))[0]
    assert (vol.name(i), vol.dir_of(i)) == ("doom.wad", "Q:\\Games\\Doom")
    assert vol.dir_of(vol.find(b"orphan", 10, float("inf"))[0]) is None  # parent unknown: never shown
    assert vol.dir_of(vol.find(b"\ngames", 10, float("inf"), True)[0]) == "Q:\\"
    vol.close()


# --- taking over the Windows key ---------------------------------------------

FIRE = Decision.FIRE | Decision.MASK


def test_windows_key_tap_opens_search_only_in_win_mode():
    d = TapDetector("win")
    assert d.on_key(VK_LWIN, True) == Decision.PASS
    assert d.on_key(VK_LWIN, False) == FIRE
    d = TapDetector("win+s")
    d.on_key(VK_LWIN, True)
    assert d.on_key(VK_LWIN, False) == Decision.PASS  # Start menu opens as usual


def test_other_windows_shortcuts_are_left_alone():
    d = TapDetector("win")
    d.on_key(VK_LWIN, True)
    assert d.on_key(ord("E"), True) == Decision.PASS
    assert d.on_key(ord("E"), False) == Decision.PASS
    assert d.on_key(VK_LWIN, False) == Decision.PASS
    # Held with another modifier (Ctrl+Win, used for virtual desktops): not a tap.
    d.on_key(VK_LWIN, True, other_mods=True)
    assert d.on_key(VK_LWIN, False) == Decision.PASS
    # A plain S typed without the Windows key is never touched.
    assert d.on_key(VK_S, True) == Decision.PASS and d.on_key(VK_S, False) == Decision.PASS


def test_win_s_opens_search_once_and_hides_the_keystroke():
    for mode in ("win+s", "win"):
        d = TapDetector(mode)
        d.on_key(VK_LWIN, True)
        assert d.on_key(VK_S, True) == Decision.SWALLOW | FIRE
        assert d.on_key(VK_S, True) == Decision.SWALLOW  # key repeat
        assert d.on_key(VK_S, False) == Decision.SWALLOW
        assert d.on_key(VK_LWIN, False) == Decision.PASS  # no second popup on release
    d = TapDetector("win+s")
    d.on_key(VK_LWIN, True)
    assert d.on_key(VK_S, True, other_mods=True) == Decision.PASS  # Win+Shift+S is the snipping tool


def test_fullscreen_apps_keep_their_keys():
    d = TapDetector("win")
    d.on_key(VK_LWIN, True)
    assert d.on_key(VK_LWIN, False, busy=True) == Decision.PASS
    d.on_key(VK_LWIN, True)
    assert d.on_key(VK_S, True, busy=True) == Decision.PASS
