import pytest
from conftest import write

from bws.classify import Classifier, clear_cache, skip_file


@pytest.fixture
def tree(tmp_path):
    clear_cache()
    # Things a person made.
    write(tmp_path / "Documents" / "taxes" / "2023 return.pdf", "x")
    write(tmp_path / "Documents" / "notes.md", "hello")
    write(tmp_path / "Downloads" / "setup.exe", "x")
    write(tmp_path / "Downloads" / "a.dll", "x")
    write(tmp_path / "Downloads" / "b.dll", "x")
    write(tmp_path / "Downloads" / "paper.pdf", "x")

    # A software project.
    proj = tmp_path / "code" / "myapp"
    write(proj / ".git" / "HEAD", "ref")
    write(proj / "package.json", "{}")
    write(proj / ".gitignore", "secret.txt\n/generated/\n*.log\n")
    write(proj / "src" / "main.js", "x")
    write(proj / "src" / "debug.log", "x")
    write(proj / "secret.txt", "x")
    write(proj / "generated" / "out.js", "x")
    write(proj / "node_modules" / "left-pad" / "index.js", "x")
    write(proj / "build" / "bundle.js", "x")
    write(proj / "docs" / "guide.md", "x")

    # "build" outside a project is just a folder name.
    write(tmp_path / "Documents" / "build" / "shed plans.txt", "x")

    # Installs and machine data.
    game = tmp_path / "Games" / "SpaceGame"
    write(game / "SpaceGame.exe", "x")
    write(game / "engine.dll", "x")
    write(game / "physics.dll", "x")
    write(game / "data" / "readme.txt", "x")
    unity = tmp_path / "Games" / "Farm"
    write(unity / "UnityPlayer.dll", "x")
    write(unity / "Farm_Data" / "notes.txt", "x")
    venv = tmp_path / "work" / "env1"
    write(venv / "pyvenv.cfg", "x")
    write(venv / "Lib" / "thing.py", "x")
    blobs = tmp_path / "stuff" / "assets"
    for i in range(8):
        write(blobs / f"chunk{i}.pak", "x")
    write(blobs / "readme.txt", "x")
    cache = tmp_path / "stuff" / "objects"
    for i in range(24):
        write(cache / f"{i:032x}", "x")
    write(tmp_path / "stuff" / ".config" / "settings.json", "{}")
    return tmp_path


@pytest.fixture
def clf(tree):
    return Classifier(protected=[str(tree / "Documents"), str(tree / "Downloads")])


def verdict(clf, path):
    return clf.explain(str(path))[0]


@pytest.mark.parametrize(
    "rel",
    [
        "Documents/taxes/2023 return.pdf",
        "Documents/notes.md",
        "Documents/build/shed plans.txt",
        "Downloads/paper.pdf",
        "code/myapp/src/main.js",
        "code/myapp/docs/guide.md",
        "code/myapp/package.json",
    ],
)
def test_kept(clf, tree, rel):
    assert not verdict(clf, tree / rel).skip


@pytest.mark.parametrize(
    "rel, rule",
    [
        ("code/myapp/node_modules/left-pad/index.js", "known junk folder"),
        ("code/myapp/.git/HEAD", "dot folder"),
        ("code/myapp/build/bundle.js", "build output"),
        ("code/myapp/secret.txt", "gitignored"),
        ("code/myapp/generated/out.js", "gitignored"),
        ("code/myapp/src/debug.log", "gitignored"),
        ("Games/SpaceGame/data/readme.txt", "program or game install"),
        ("Games/Farm/Farm_Data/notes.txt", "program or game install"),
        ("work/env1/Lib/thing.py", "program or game install"),
        ("stuff/assets/readme.txt", "machine data"),
        ("stuff/objects/" + "0" * 31 + "1", "machine data"),
        ("stuff/.config/settings.json", "dot folder"),
    ],
)
def test_skipped(clf, tree, rel, rule):
    v = verdict(clf, tree / rel)
    assert v.skip, rel
    assert v.rule == rule


def test_protected_folder_is_never_judged_as_an_install(clf, tree):
    # Downloads holds an exe and two dlls, which would look like an install anywhere else.
    assert not verdict(clf, tree / "Downloads").skip


def test_user_overrides(tree):
    clf = Classifier(exclude=[str(tree / "Documents" / "taxes")], include=[str(tree / "Games" / "SpaceGame")])
    assert verdict(clf, tree / "Documents" / "taxes" / "2023 return.pdf").rule == "excluded in settings"
    assert not verdict(clf, tree / "Games" / "SpaceGame" / "data" / "readme.txt").skip


def test_quick_reject(clf):
    assert clf.quick_reject(r"C:\Windows\System32\drivers\etc\hosts")
    assert clf.quick_reject(r"D:\work\app\node_modules\x\index.js")
    assert clf.quick_reject(r"C:\Users\me\AppData\Local\Temp\x.tmp")
    assert clf.quick_reject(r"D:\repo\.git\index.lock")
    assert not clf.quick_reject(r"D:\Photos\2024\beach.jpg")


def test_skip_file():
    assert skip_file("desktop.ini", 0)
    assert skip_file("~$report.docx", 0)
    assert skip_file("download.crdownload", 0)
    assert skip_file("secret.txt", 0x2)  # hidden
    assert not skip_file("report.docx", 0x20)


def test_phone_media_folders_are_kept(tmp_path):
    # Android apps drop a .nomedia file into folders of the user's own photos and videos.
    clear_cache()
    d = tmp_path / "WhatsApp backup" / "Media" / "WhatsApp Video" / "Private"
    write(d / ".nomedia", "")
    write(d / "VID-20220801-WA0001.mp4", "x")
    clf = Classifier(protected=[str(tmp_path)])  # the temp folder itself sits under AppData
    assert not clf.explain(str(d / "VID-20220801-WA0001.mp4"))[0].skip
