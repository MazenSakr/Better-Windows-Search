import json

from bws import sysstatus
from bws.apps import CONTROL_PANEL, SETTING, WINDOWS_SETTINGS, Entry, Launcher, keyword_text, match_score, parse_tasks
from bws.winutil import RUN_PREFIX, split_command

TASKS_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<applications xmlns="http://schemas.microsoft.com/windows/cpltasks/v1"
    xmlns:sh="http://schemas.microsoft.com/windows/tasks/v1" xmlns:sh2="http://schemas.microsoft.com/windows/tasks/v2">
  <application id="{D555645E-D4F8-4C29-A827-D93C859C4F2A}">
    <sh:task id="{ee439e7e-ce1e-4abe-9ea8-50f12ed01fe0}">
      <sh:name>@shell32.dll,-24067</sh:name>
      <sh:keywords>@shell32.dll,-25214</sh:keywords>
      <sh:keywords>@shell32.dll,-25144</sh:keywords>
      <sh2:controlpanel name="Microsoft.EaseOfAccessCenter" page="pageQuestionsCognitive"/>
    </sh:task>
    <sh:task id="{BD256B65-94BE-4194-84BF-41D50D0EF26E}">
      <sh:name>@shell32.dll,-1</sh:name>
      <sh:command>%windir%\\system32\\SystemPropertiesAdvanced.exe</sh:command>
      <sh:conditions><sh:condition name="shcond://v1#IsUserAdmin"/></sh:conditions>
    </sh:task>
    <sh:task id="{11111111-1111-1111-1111-111111111111}"><sh:name>no command</sh:name></sh:task>
  </application>
  <category id="1"><sh:task idref="{BD256B65-94BE-4194-84BF-41D50D0EF26E}"/></category>
</applications>"""


def test_parse_tasks_reads_both_command_forms():
    tasks = parse_tasks(TASKS_XML)
    assert set(tasks) == {"{EE439E7E-CE1E-4ABE-9EA8-50F12ED01FE0}", "{BD256B65-94BE-4194-84BF-41D50D0EF26E}"}
    cmd, words = tasks["{EE439E7E-CE1E-4ABE-9EA8-50F12ED01FE0}"]
    assert cmd == r"%windir%\system32\control.exe /name Microsoft.EaseOfAccessCenter /page pageQuestionsCognitive"
    assert words == ["@shell32.dll,-25214", "@shell32.dll,-25144"]
    assert tasks["{BD256B65-94BE-4194-84BF-41D50D0EF26E}"] == (r"%windir%\system32\SystemPropertiesAdvanced.exe", [])


def test_keyword_text_dedupes_and_lowercases():
    assert keyword_text(["Accomodate;Adjust;for;", "adjust;Cognitive;"]) == "accomodate adjust for cognitive"


def test_split_command():
    assert split_command(r"C:\Windows\system32\rundll32.exe shell32.dll,Control_RunDLL main.cpl,,1") == (
        r"C:\Windows\system32\rundll32.exe", "shell32.dll,Control_RunDLL main.cpl,,1")
    assert split_command(r'"C:\Program Files\App\x.exe" /a b') == (r"C:\Program Files\App\x.exe", "/a b")
    assert split_command(r"C:\Program Files\Tool\tool.exe /quiet") == (r"C:\Program Files\Tool\tool.exe", "/quiet")
    assert split_command(r"C:\Windows\system32\netplwiz.exe") == (r"C:\Windows\system32\netplwiz.exe", "")
    assert split_command("control /name Microsoft.Sound") == ("control", "/name Microsoft.Sound")


def test_settings_page_ranks_above_control_panel_and_keywords_match():
    page = Entry("Power & sleep", "ms-settings:powersleep", SETTING, "battery", WINDOWS_SETTINGS)
    applet = Entry("Power Options", "::{x}", SETTING, "control panel", CONTROL_PANEL)
    task = Entry("Edit environment variables for your account", RUN_PREFIX + "rundll32.exe sysdm.cpl,EditEnvironmentVariables",
                 SETTING, "path variables env", CONTROL_PANEL)
    assert match_score("power", page) > match_score("power", applet) > 0
    assert match_score("environment variables", task) > 1.0
    assert match_score("path var", task) > 0  # through Windows' own keywords


def test_launcher_reads_control_panel_cache(tmp_path):
    (tmp_path / "controlpanel.json").write_text(json.dumps([
        ["Device Manager", RUN_PREFIX + r"%windir%\system32\control.exe /name Microsoft.DeviceManager", "devices drivers"],
    ]), encoding="utf-8")
    hits = Launcher(tmp_path).find("drivers")
    assert [(e.name, e.place) for _, e in hits] == [("Device Manager", CONTROL_PANEL)]
    assert Launcher(tmp_path).find("drivers", {"app"}) == []


# --- status row --------------------------------------------------------------


def test_battery_from_power_status():
    assert sysstatus.battery_from(1, 8, 76) == sysstatus.Battery(76, True, True)
    assert sysstatus.battery_from(0, 0, 40) == sysstatus.Battery(40, False, False)
    assert sysstatus.battery_from(1, 0, 100) == sysstatus.Battery(100, True, False)  # full, plugged in
    assert sysstatus.battery_from(1, 128, 255) is None  # desktop: no system battery
    assert sysstatus.battery_from(255, 255, 255) is None  # unknown


def test_glyphs_follow_the_reading():
    assert sysstatus.battery_glyph(sysstatus.Battery(4, False, False)) == chr(0xE850)
    assert sysstatus.battery_glyph(sysstatus.Battery(100, False, False)) == chr(0xE83F)
    assert sysstatus.battery_glyph(sysstatus.Battery(100, True, False)) == chr(0xEA93)
    assert sysstatus.volume_glyph(sysstatus.Volume(50, True)) == sysstatus.GLYPH_MUTE
    assert sysstatus.volume_glyph(sysstatus.Volume(0, False)) == sysstatus.GLYPH_MUTE
    assert sysstatus.volume_glyph(sysstatus.Volume(90, False)) == chr(0xE995)
    assert sysstatus.wifi_glyph(sysstatus.Wifi("home", 90)) == chr(0xE701)
    assert sysstatus.wifi_glyph(sysstatus.Wifi("cafe", 10)) == chr(0xE872)
