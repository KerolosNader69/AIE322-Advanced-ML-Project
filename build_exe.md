# Building the Windows exe (Ursina game)

`ursina_app.py` is the final 3D game. This file records how it is packaged with PyInstaller and what was
tested. Nothing here touches `env.py`, `agents/`, `evaluate.py`, `scripts/`, `results/`, `tests/` or `viz.py`.

## 1. Set up (one time)

Use a clean virtual environment so PyInstaller only bundles what the game needs (the project's main
environment also has torch, matplotlib, pygame and so on, which the game does not use).

```bash
python -m venv .venv_ursina
.venv_ursina/Scripts/python.exe -m pip install ursina pyinstaller numpy
```

Tested with: Python 3.13.3, ursina 8.3.0, Panda3D 1.10.16, PyInstaller 6.22.3, numpy 2.5.5.

## 2. Run from source

```bash
.venv_ursina/Scripts/python.exe ursina_app.py
```

Optional flags (used for testing): `--policy dp|qlearning|reinforce`, `--seed N`, `--autostart`,
`--exit-on-end`, `--screenshot out.png`, `--menu-screenshot out.png`, `--page menu|characters`,
`--size 1920x1080` (window size), `--focus <row>` (focused menu row), `--player <name>` (selected player),
`--shot-delay S` (seconds before `--menu-screenshot`).

## 3. Build command

The command from the task does **not** produce a working exe on its own:

```bash
pyinstaller --noconfirm --onefile --windowed --add-data "assets;assets" ursina_app.py
```

It builds, but the exe stops at start-up with `missing model: 'cube'`, because Ursina's own models, fonts
and textures are data files that PyInstaller does not collect. Adding `--collect-all ursina` fixes that,
and then it stops with `Your Config.prc file must name at least one valid panda display library`, because
Panda3D loads its OpenGL display plugin dynamically. Adding `--collect-all panda3d` fixes that too.

**Working command (tested):**

```bash
pyinstaller --noconfirm --onefile --windowed --collect-all ursina --collect-all panda3d --add-data "assets;assets" ursina_app.py
```

With the virtual environment above, run it as
`.venv_ursina/Scripts/python.exe -m PyInstaller <same arguments>`.
The exe is written to `dist/ursina_app.exe`: **75.0 MB (75,011,215 bytes)** with the redesigned UI
(it was 72.8 MB before; the UI fonts, shapes, backgrounds and 512 px portraits add about 2.2 MB).
PyInstaller also creates `build/` and `ursina_app.spec`; they can be deleted or ignored.

`env.py`, `agents/`, `ui_kit.py` and `ui_screens.py` are bundled automatically, because `ursina_app.py`
imports them. Everything under `assets/` (including the new `assets/ui/`) goes in through `--add-data`.

## 3b. UI assets (menus and Characters page)

The menus are drawn by `ui_screens.py` with the widgets in `ui_kit.py`. Their files live in `assets/ui/`:

| Folder | Contents | Made by |
|---|---|---|
| `assets/ui/fonts/` | Rajdhani-Bold, Rajdhani-SemiBold (display), Barlow-Regular / Medium / SemiBold (body), with `Rajdhani-OFL.txt` and `Barlow-OFL.txt` | downloaded from the official Google Fonts repo (github.com/google/fonts, `ofl/rajdhani`, `ofl/barlow`); SIL Open Font License 1.1; about 1.1 MB |
| `assets/ui/shapes/` | rounded-rect / outline / shadow / glow 9-slices, circle, ring, chevron icon | `tools/make_ui_assets.py` |
| `assets/ui/bg/` | gradient, vignette, film grain, grid, soft spot light | `tools/make_ui_assets.py` |
| `assets/ui/sfx/` | two quiet UI ticks (menu only, never while a character sound plays) | `tools/make_ui_assets.py` |
| `assets/ui/portraits/` | 512 x 512 copies of the six character PNGs for the menus (fit inside a transparent square, centred, no crop, LANCZOS) | `tools/make_ui_assets.py` from `../characters_original/` |

Regenerate them with `python tools/make_ui_assets.py` (`--portrait-size 768` for bigger portraits).
The in-game sprites in `assets/characters/` (256 px) are untouched. A PNG dropped into an
`assets/characters/` folder next to the exe still wins over the bundled portrait, and a missing UI asset
or font only prints a warning (Ursina's default font is the fallback).

## 4. Characters

The Characters page lists three playable characters (EyadElmogy, AbdelAty, DanAdam). Each has an enemy that is
used as the chaser sprite; the page shows only the paired enemy of the selected player (smaller, with an
"Enemy: <name>" label), never a list of all enemies. The mapping and the file names live in one dictionary,
`CHARACTERS`, at the top of `ursina_app.py`; the files are read from `assets/characters/`:

| Player (shown) | File | Chaser (hidden) | File |
|---|---|---|---|
| EyadElmogy | EyadElmogi.png | KenzyMadbouly | KenzyMadbouly.png |
| AbdelAty | abdelati.png | MoamenEldeeb | MoamenEldeeb.png |
| DanAdam | DanAdam.png | MortadaMansour | MortadaMansour.png |

- All six PNGs must be in `assets/characters/` when the exe is built (`--add-data "assets;assets"`).
  They are 256 x 256 px, which keeps the exe small.
- The exe also looks for an `assets/characters/` folder **next to the exe** first, so a sprite can be replaced
  without rebuilding.
- A missing file does not crash the game: the player becomes the built-in Robot, the chaser becomes a plain
  orange sphere (a plain orange circle on the Characters page), and a warning is printed (visible only when
  running from source).
- `python check_pairing.py` (with the virtual environment's Python) prints each player with its enemy.

## 5. Things to keep in mind for the report

- **Training happens at runtime inside the exe.** Value Iteration solves in a fraction of a second. Q-learning
  and REINFORCE train (5,000 episodes, one training seed) the first time they are chosen, while the screen
  shows "Training...". On the development machine that was a second or two; it can be noticeably slower
  on a weaker PC. Each policy is trained once and cached until the exe is closed.
- The exe is a one-file build: on every start it unpacks itself into the user's temp folder
  (`%TEMP%`, roughly the exe size), so the first launch takes a few seconds and needs that free space.
- A `--windowed` exe has no console, so the `[ursina_app] ... outcome=...` line the game prints at the end of each
  episode is not visible. Run from source to see it.
- The player and the chaser ride open-top cars (blue for the player, red for the enemy) built from Ursina
  primitives, so no extra image files are needed.
- The game animates a live episode: each move is a real `env.step(agent.act(state))` call, with the
  environment seeded by the chosen seed. HUD values and the end-of-episode banner come from `env.step()`'s
  reward, the decoded state and `info["outcome"]`.

## 6. Verification record

| Check | Result |
|---|---|
| `python -m pytest -q` | 18 passed |
| `python check_ursina_logic.py` (headless, DP, seed 1000) | outcome goal, 14 steps, reward 92 |
| `python ursina_app.py` (menu appears) | yes, menu screenshot checked |
| Live DP, seed 1000, from source | `outcome=goal steps=14 reward=92` |
| Live DP, seed 1000, inside `dist/ursina_app.exe` | `outcome=goal steps=14 reward=92`, exit code 0 |

UI redesign (2026-12-20):

| Check | Result |
|---|---|
| `python -m pytest -q` | 18 passed |
| `python check_pairing.py` | PASS on every line |
| `python check_ursina_logic.py` | goal, 14 steps, reward 92 |
| Keyboard test through `app.input()` (menu rows, Characters page, sound stop-then-play, selection kept after Back, game keys, quit) | 35 / 35 passed |
| Missing player PNG / enemy PNG / sound | Robot, orange circle / sphere, warning only |
| `dist/ursina_app.exe` (menu, Characters page, game) | new fonts and images shown, exit code 0, 75.0 MB |
