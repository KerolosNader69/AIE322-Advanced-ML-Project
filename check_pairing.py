"""Print every playable character with its hidden enemy (the chaser), from the table in ursina_app.py.

Run:  .venv_ursina/Scripts/python.exe check_pairing.py   (needs ursina installed, opens no window)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ursina_app as U  # noqa: E402

EXPECTED = {"EyadElmogy": "KenzyMadbouly", "AbdelAty": "MoamenEldeeb", "DanAdam": "MortadaMansour"}
EXPECTED_FILES = {"EyadElmogy": ("EyadElmogi.png", "KenzyMadbouly.png"),
                  "AbdelAty": ("abdelati.png", "MoamenEldeeb.png"),
                  "DanAdam": ("DanAdam.png", "MortadaMansour.png")}
ok = True
print("players shown to the user, in order:", U.PLAYERS)
for player in U.PLAYERS:
    ename, efile = U.enemy_for(player)
    pfile = U.CHARACTERS[player]["file"]
    found = U.find_character_file(pfile) is not None and U.find_character_file(efile) is not None
    good = ename == EXPECTED[player] and (pfile, efile) == EXPECTED_FILES[player] and found
    ok &= good
    print(f"{player:11s} ({pfile:15s}) -> enemy {ename:15s} ({efile:18s}) files present: {found}  {'PASS' if good else 'FAIL'}")
hidden = [c["enemy"] for c in U.CHARACTERS.values()]
leak = [e for e in hidden if e in U.PLAYERS]
print("enemies listed as players:", leak or "none", "PASS" if not leak else "FAIL")
ok &= not leak
print("default player:", U.PLAYERS[U.PLAYERS.index(U.DEFAULT_PLAYER)])
sys.exit(0 if ok else 1)
