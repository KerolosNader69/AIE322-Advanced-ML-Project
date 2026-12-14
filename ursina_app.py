"""Fuel Navigator 3D: the final live game, built with Ursina.

A main menu (Start, Policy, Seed, Speed, Path trail, Chaser, Characters, Quit) and a separate Characters
page lead to a 3D board. The chosen
policy plays ONE live greedy episode: every move is a real call to FuelNavigatorEnv.step(agent.act(s)).
Reward, fuel, coins and the final outcome shown in the HUD and banner come straight from env.step()
(its reward, the decoded state and info["outcome"]); the UI never recalculates a rule.

The layout (walls, hazards, collectibles, recharge stations, start, goal, grid size) is read from
env.py. The player rides a blue open-top car and the chaser (its paired enemy) a red one; both cars are
built from primitives. The chaser is display only: it re-plays the agent's own path three steps behind and
never touches the env, the rewards or any result.

Menu:  UP/DOWN move, LEFT/RIGHT change a value, ENTER select, ESC quit.
Characters page: LEFT/RIGHT (or the Prev / Next buttons) change character, ENTER or ESC go back.
                 It also shows the selected player's paired enemy (the chaser) with its name.
Game:  SPACE next seed, N next policy, ESC back to the menu. Mouse drag orbits, scroll zooms.

Run from the project root:  python ursina_app.py
Options for testing:        --policy dp|qlearning|reinforce  --seed N  --autostart  --exit-on-end
                            --screenshot out.png  (saves a frame after the episode ends, then exits)
                            --page characters --menu-screenshot out.png  (screenshot of that page)
Build the Windows exe:      see build_exe.md
"""
import argparse
import math
import os
import sys
import time as pytime

# --- locate the project (script folder, or PyInstaller's unpack folder when frozen) -----------
FROZEN = getattr(sys, "frozen", False)
BASE = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
EXE_DIR = os.path.dirname(sys.executable) if FROZEN else BASE
sys.path.insert(0, BASE)

import env as E  # noqa: E402  (the unchanged model; layout constants come from here)
from agents.dp import DPAgent  # noqa: E402
from agents.qlearning import QLearningAgent  # noqa: E402
from agents.reinforce import ReinforceAgent  # noqa: E402

from pathlib import Path  # noqa: E402

from ursina import (Entity, Text, Button, Ursina, Vec2, Vec3, camera, color, window,  # noqa: E402
                    application, held_keys, mouse, scene, destroy, AmbientLight,
                    DirectionalLight, Texture, Audio)
from ursina.shaders import lit_with_shadows_shader, unlit_shader  # noqa: E402
from ursina.models.procedural.cone import Cone  # noqa: E402
from ursina.models.procedural.cylinder import Cylinder  # noqa: E402

N = E.GRID_SIZE
VOLUME = 0.6   # volume of the character sound on the Characters page (0 to 1)
CHASE_LAG = 3  # the chaser stays this many path steps behind the agent
POLICIES = [("dp", "Value Iteration (DP)"), ("qlearning", "Q-learning"), ("reinforce", "REINFORCE")]
SPEEDS = [("Slow", 2), ("Normal", 4), ("Fast", 8)]  # steps per second
ROWS = ["start", "policy", "seed", "speed", "trail", "chaser", "characters", "quit"]
OUTCOME_TEXT = {"goal": "GOAL REACHED", "hazard": "HAZARD", "no_fuel": "OUT OF FUEL",
                "timeout": "TIME LIMIT"}
OUTCOME_COLOR = {"goal": "#5cd67a", "hazard": "#ff5a5a", "no_fuel": "#ffb347", "timeout": "#9aa7c7"}

# ---- characters: the ONLY place with file names (files live in assets/characters/) ----------------
# Players are listed on the Characters page in this order. Each player has a hidden enemy that is
# used only as the chaser sprite; enemies are never listed in the UI. Pairing is by this table.
CHARACTERS = {
    "EyadElmogy": {"file": "EyadElmogi.png", "enemy": "KenzyMadbouly", "enemy_file": "KenzyMadbouly.png",
                   "sound": "assets/sounds/EyadElmogy.ogg"},
    "AbdelAty":   {"file": "abdelati.png",   "enemy": "MoamenEldeeb",   "enemy_file": "MoamenEldeeb.png",
                   "sound": "assets/sounds/AbdelAty.ogg"},
    "DanAdam":    {"file": "DanAdam.png",    "enemy": "MortadaMansour", "enemy_file": "MortadaMansour.png",
                   "sound": "assets/sounds/DanAdam.ogg"},
}
# "sound" (players only, never enemies) is played once when the player is picked on the Characters page.
PLAYERS = list(CHARACTERS)            # display order on the Characters page
DEFAULT_PLAYER = "EyadElmogy"


# ================================================================ policies (trained once, cached)
_policy_cache = {}


def policy_ready(key):
    return key in _policy_cache


def get_policy(key):
    """Solve (DP) or train (Q-learning, REINFORCE) once; later calls reuse the cached agent.

    Same recipe as viz.py: env seed 0, agent seed 0 (the first of the five training seeds).
    """
    if key not in _policy_cache:
        env = E.FuelNavigatorEnv(seed=0)
        if key == "dp":
            agent = DPAgent(env).train()
        elif key == "qlearning":
            agent = QLearningAgent(env, seed=0).train()
        else:
            agent = ReinforceAgent(env, seed=0).train()
        _policy_cache[key] = agent
    return _policy_cache[key]


# ================================================================ character files
_warned = set()


def warn(msg):
    """Print each warning once (the game keeps running with a placeholder)."""
    if msg not in _warned:
        _warned.add(msg)
        print(f"[ursina_app] WARNING: {msg}", flush=True)


def find_character_file(fname):
    """Full path of assets/characters/<fname>, or None. A copy next to the exe wins over the bundled one."""
    for folder in (os.path.join(EXE_DIR, "assets", "characters"), os.path.join(BASE, "assets", "characters")):
        path = os.path.join(folder, fname)
        if os.path.isfile(path):
            return path
    return None


def find_asset_file(rel):
    """Full path of a project file such as 'assets/sounds/X.ogg', or None. A copy next to the exe wins."""
    for root in (EXE_DIR, BASE):
        path = os.path.join(root, *rel.split("/"))
        if os.path.isfile(path):
            return path
    return None


def enemy_for(player):
    """(enemy display name, enemy file name) paired with a player by the CHARACTERS table."""
    info = CHARACTERS[player]
    return info["enemy"], info["enemy_file"]


# ================================================================ small helpers
def cell_pos(r, c, y=0.0):
    """Grid cell (row, col) -> world position. Row 0 is the far edge, so the map reads like the 2D one."""
    return Vec3(c - (N - 1) / 2, y, (N - 1) / 2 - r)


class lit_scope:
    """Entities created inside get the lit+shadows shader; UI entities (created outside) stay plain."""
    def __enter__(self):
        Entity.default_shader = lit_with_shadows_shader

    def __exit__(self, *exc):
        Entity.default_shader = None


def hexc(h, a=255):
    h = h.lstrip("#")
    return color.rgba32(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


# ================================================================ 3D board
class Board(Entity):
    """All static scenery plus the animated bits (coins, recharge glow, flag), built from env.py."""

    def __init__(self):
        super().__init__()
        self.coins = []        # one entry per env.COLLECTIBLES index (same order as the mask bits)
        self.glows = []
        self.flag = None
        for r in range(N):
            for c in range(N):
                cell = (r, c)
                tone = hexc("#8d93a8") if (r + c) % 2 == 0 else hexc("#6f7690")
                if cell in E.WALLS:
                    Entity(parent=self, model="cube", color=hexc("#2a2c36"), position=cell_pos(r, c, -0.1),
                           scale=(0.98, 0.2, 0.98))
                    Entity(parent=self, model="cube", color=hexc("#3a3d4c"), position=cell_pos(r, c, 0.65),
                           scale=(0.92, 1.3, 0.92))
                    continue
                if cell in E.HAZARDS:
                    tone = hexc("#5a2a2e")
                elif cell == E.GOAL:
                    tone = hexc("#4fbf6a")
                elif cell == E.START:
                    tone = hexc("#7fb2ff")
                elif cell in E.RECHARGE:
                    tone = hexc("#4a6fa5")
                Entity(parent=self, model="cube", color=tone, position=cell_pos(r, c, -0.1),
                       scale=(0.98, 0.2, 0.98))
                if cell in E.HAZARDS:
                    for dx, dz, h in ((-0.2, -0.18, 0.55), (0.22, -0.05, 0.7), (-0.02, 0.22, 0.6)):
                        Entity(parent=self, model=Cone(8, radius=0.16, height=h), color=hexc("#e03a3a"),
                               position=cell_pos(r, c, 0) + Vec3(dx, 0, dz))
                elif cell in E.RECHARGE:
                    Entity(parent=self, model=Cylinder(16, radius=0.2, height=0.7), color=hexc("#2f7de1"),
                           position=cell_pos(r, c, 0))
                    glow = Entity(parent=self, model="sphere", color=hexc("#8fd0ff"), shader=unlit_shader,
                                  position=cell_pos(r, c, 0.78), scale=0.3)
                    self.glows.append(glow)
                elif cell == E.GOAL:
                    Entity(parent=self, model="cube", color=hexc("#d9d9d9"), position=cell_pos(r, c, 0.6),
                           scale=(0.05, 1.2, 0.05))
                    self.flag = Entity(parent=self, model="quad", color=hexc("#23c552"), double_sided=True,
                                       position=cell_pos(r, c, 1.0) + Vec3(0.22, 0, 0), scale=(0.44, 0.3))
                elif cell == E.START:
                    Entity(parent=self, model="circle", color=hexc("#ffffff"), rotation_x=90,
                           position=cell_pos(r, c, 0.011), scale=0.7)
        for i, (r, c) in enumerate(E.COLLECTIBLES):
            holder = Entity(parent=self, position=cell_pos(r, c, 0.5))
            Entity(parent=holder, model=Cylinder(20, radius=0.22, height=0.06, start=-0.03),
                   color=hexc("#ffcc1f"), rotation_x=90)
            self.coins.append(holder)

    def reset_coins(self):
        for h in self.coins:
            h.enabled = True

    def animate(self, t):
        for i, h in enumerate(self.coins):
            h.rotation_y = t * 140 + i * 40
            h.y = 0.5 + 0.08 * math.sin(t * 3 + i)
        for g in self.glows:
            s = 0.3 + 0.05 * math.sin(t * 4)
            g.scale = s
        if self.flag:
            self.flag.rotation_y = 12 * math.sin(t * 3)


# ================================================================ agent / chaser visuals
def make_robot():
    root = Entity()
    Entity(parent=root, model="cube", color=hexc("#8fa3c9"), position=(0, 0.42, 0), scale=(0.5, 0.5, 0.4))
    for sx in (-1, 1):
        Entity(parent=root, model="sphere", color=hexc("#ffffff"), position=(0.11 * sx, 0.5, -0.19), scale=0.14)
        Entity(parent=root, model="sphere", color=hexc("#101010"), position=(0.11 * sx, 0.5, -0.255), scale=0.07)
    Entity(parent=root, model="cube", color=hexc("#5c6a8a"), position=(0, 0.78, 0), scale=(0.04, 0.2, 0.04))
    Entity(parent=root, model="sphere", color=hexc("#ff4040"), position=(0, 0.9, 0), scale=0.1)
    return root


_tex_cache = {}


def load_texture(path):
    from PIL import Image
    if path not in _tex_cache:
        _tex_cache[path] = Texture(Image.open(path).convert("RGBA"))
    return _tex_cache[path]


def make_sprite(path):
    """A PNG standing on the cell as a camera-facing billboard."""
    return Entity(model="quad", texture=load_texture(path), billboard=True, shader=unlit_shader,
                  position=(0, 0.5, 0), scale=(0.9, 0.9))


def make_player(name):
    """The player's sprite, or the placeholder Robot (plus a console warning) if its file is missing."""
    fname = CHARACTERS[name]["file"]
    path = find_character_file(fname)
    if path:
        return make_sprite(path)
    warn(f"player '{name}': file '{fname}' not found in assets/characters/, using the placeholder Robot")
    with lit_scope():
        robot = make_robot()
    robot.rider_kind = "robot"
    return robot


def make_enemy(player):
    """The chaser: the enemy paired with this player, or a plain orange sphere if its file is missing."""
    ename, efile = enemy_for(player)
    path = find_character_file(efile)
    if path:
        return make_sprite(path)
    warn(f"enemy '{ename}' (chaser for '{player}'): file '{efile}' not found in assets/characters/, "
         "using a plain orange sphere")
    with lit_scope():
        ball = Entity(model="sphere", color=hexc("#ff8a1f"), position=(0, 0.3, 0), scale=0.55)
    ball.rider_kind = "sphere"
    return ball


class Car(Entity):
    """An open-top car built from primitives; the rider (sprite / Robot / sphere) sits in the cabin.

    The car faces +z locally. set_heading() picks the direction of travel; tick() turns the car
    smoothly towards it and spins the wheels a little while it is moving.
    """
    TURN_RATE = 540.0     # degrees per second (a 90 degree turn takes about 0.17 s)
    WHEEL_SPIN = 420.0    # degrees per second while moving

    def __init__(self, body_color, rider):
        super().__init__()
        body, trim = hexc(body_color), hexc("#1b1d24")
        seat = hexc("#2a2d38")
        self.wheels = []
        with lit_scope():
            def box(color_, pos, scl):
                return Entity(parent=self, model="cube", color=color_, position=pos, scale=scl)
            box(body, (0, 0.16, 0), (0.52, 0.10, 0.84))             # lower body
            box(body, (0, 0.25, 0.30), (0.46, 0.08, 0.22))          # hood (narrower than the lower body)
            box(trim, (0, 0.225, -0.05), (0.38, 0.02, 0.44))        # dark cabin floor
            for sx in (-1, 1):
                box(body, (0.21 * sx, 0.28, -0.05), (0.04, 0.12, 0.46))   # cabin walls
            box(body, (0, 0.28, -0.29), (0.42, 0.12, 0.04))         # rear wall
            box(body, (0, 0.29, 0.19), (0.42, 0.10, 0.04))          # dashboard / windshield base
            for sx in (-1, 1):
                box(seat, (0.09 * sx, 0.27, -0.12), (0.15, 0.08, 0.14))   # two seats
                box(seat, (0.09 * sx, 0.33, -0.2), (0.15, 0.12, 0.03))    # seat backs
                Entity(parent=self, model="sphere", color=hexc("#ffeaa0"), position=(0.17 * sx, 0.18, 0.43),
                       scale=0.07)                                   # headlights
            for sx in (-1, 1):
                for sz in (-1, 1):
                    holder = Entity(parent=self, position=(0.28 * sx, 0.10, 0.28 * sz))
                    Entity(parent=holder, model=Cylinder(14, radius=0.10, height=0.08, start=-0.04),
                           color=hexc("#15161b"), rotation_z=90)           # tyre (axle along x)
                    Entity(parent=holder, model="cube", color=hexc("#c9ccd6"), position=(0.045 * sx, 0, 0),
                           scale=(0.02, 0.05, 0.15))                  # hub bar, so the spin can be seen
                    self.wheels.append(holder)
        # ---- rider: sits in the cabin, upright, shoulders and face above the car body
        self.rider = rider
        rider.parent = self
        kind = getattr(rider, "rider_kind", "sprite")
        if kind == "sprite":
            rider.position, rider.scale = (0, 0.52, -0.06), (0.6, 0.6)
        elif kind == "robot":
            rider.position, rider.scale = (0, 0.14, -0.08), (0.75, 0.75, 0.75)
        else:  # plain sphere
            rider.position, rider.scale = (0, 0.46, -0.06), 0.36
        self.rider_kind = kind
        self.yaw = 90.0               # facing +x (towards the right edge of the map) until the first move
        self.target_yaw = 90.0
        self.moving = False
        self.rotation_y = self.yaw
        self.scale = 1.2              # the car is a little bigger than one tile's width of body, wheels stay on the tile

    def set_heading(self, cell_from, cell_to):
        dx, dz = cell_to[1] - cell_from[1], -(cell_to[0] - cell_from[0])
        if dx or dz:
            self.target_yaw = math.degrees(math.atan2(dx, dz))

    def tick(self, dt, view_yaw):
        """Smooth turn towards target_yaw, spin the wheels if moving, keep the rider facing the camera."""
        diff = (self.target_yaw - self.yaw + 180.0) % 360.0 - 180.0
        self.yaw += max(-self.TURN_RATE * dt, min(self.TURN_RATE * dt, diff))
        self.rotation_y = self.yaw
        if self.moving:
            for w in self.wheels:
                w.rotation_x += self.WHEEL_SPIN * dt
        if self.rider_kind == "robot":
            self.rider.rotation_y = view_yaw - self.yaw   # the Robot looks at the camera (sprites billboard)


# ================================================================ the whole app
class Game(Entity):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.t0 = pytime.perf_counter()
        # ---- settings (chosen in the menu)
        self.policy_i = [k for k, _ in POLICIES].index(args.policy)
        self.seed = args.seed
        self.speed_i = 1
        self.trail_on = True
        self.chaser_on = True
        self.player_i = PLAYERS.index(DEFAULT_PLAYER)   # kept when the user goes back to the main menu
        # ---- state
        self.mode = "menu"          # menu | training | play
        self.row_i = ROWS.index("start")
        self.env = None
        self.agent_act = None
        self.state = None
        self.steps = 0
        self.total = 0.0
        self.fuel = E.MAX_FUEL
        self.mask = 0
        self.cells = []             # path of (row, col): cells[0] = start, cells[k] after step k
        self.outcome = None
        self.anim = None            # dict while a move is animating
        self.next_step_at = 0.0
        self.trail = []
        self.shot_at = None
        self._sound = None          # the Audio currently playing on the Characters page
        self._build_scene()
        self._build_menu()
        self._build_hud()
        self.show_menu()

    # ------------------------------------------------------------ scene
    def _build_scene(self):
        window.color = hexc("#14161d")
        with lit_scope():
            self.board = Board()
        AmbientLight(color=color.rgba32(110, 110, 125, 255))
        sun = DirectionalLight(shadows=True, shadow_map_resolution=Vec2(2048, 2048), rotation=(55, -35, 0))
        sun.look_at(Vec3(1, -2, 0.6))
        self.sun = sun
        # a big dark ground so the board does not float in the void
        with lit_scope():
            Entity(model="cube", color=hexc("#1c1f29"), position=(0, -0.45, 0), scale=(N + 3, 0.5, N + 3))
        sun.update_bounds(self.board)
        # camera orbit: the pivot sits at the board centre; the camera hangs behind it
        self.pivot = Entity(position=(0, 0, 0), rotation=(48, 0, 0))
        camera.parent = self.pivot
        camera.position = (0, 0, -21)
        camera.rotation = (0, 0, 0)
        camera.fov = 38
        self.agent_vis = None
        self.chaser_vis = None
        self._make_visuals()

    def _make_visuals(self):
        """(Re)build the player and its paired enemy (the chaser) for the selected character."""
        for v in (self.agent_vis, self.chaser_vis):
            if v is not None:
                destroy(v)
        player = PLAYERS[self.player_i]
        self.agent_vis = Car("#2f6fe0", make_player(player))    # player: blue car
        self.agent_vis.position = cell_pos(*E.START)
        self.chaser_vis = Car("#d93030", make_enemy(player))    # paired enemy: red car (the chaser)
        self.chaser_vis.enabled = False

    # ------------------------------------------------------------ menu UI
    ROW_Y0, ROW_DY = 0.25, 0.072

    def _row_y(self, key):
        return self.ROW_Y0 - ROWS.index(key) * self.ROW_DY

    def _build_menu(self):
        ui = camera.ui
        # full-screen dim (about 60% black) shared by the main menu and the Characters page
        self.dim = Entity(parent=ui, model="quad", color=color.rgba32(0, 0, 0, 153), scale=(2.2, 1.3), z=0.5)
        # ---------- main menu
        self.menu_root = Entity(parent=ui)
        Entity(parent=self.menu_root, model="quad", color=color.rgba32(12, 14, 20, 150), scale=(0.95, 0.92),
               z=0.3)
        Text(parent=self.menu_root, text="FUEL NAVIGATOR", position=(0, 0.40), origin=(0, 0), scale=2.4,
             color=hexc("#ffcc1f"))
        Text(parent=self.menu_root, text="3D live game", position=(0, 0.34), origin=(0, 0), scale=1.1,
             color=hexc("#9aa7c7"))
        # highlight bar sits BEHIND the texts and buttons (larger z = further from the camera)
        self.hl = Entity(parent=self.menu_root, model="quad", color=hexc("#34527f"), scale=(0.84, 0.062), z=0.1)
        self.row_label, self.row_value = {}, {}
        self.menu_buttons = {}
        names = {"policy": "Policy", "seed": "Seed", "speed": "Speed", "trail": "Path trail", "chaser": "Chaser"}
        for key in ROWS:
            y = self._row_y(key)
            if key in ("start", "characters", "quit"):
                label = {"start": "Start", "characters": "Characters", "quit": "Quit"}[key]
                col = {"start": "#2f7de1", "characters": "#7a56c8", "quit": "#555a6b"}[key]
                self.menu_buttons[key] = Button(parent=self.menu_root, text=label, position=(0, y),
                                                scale=(0.3, 0.05), color=hexc(col),
                                                on_click=(lambda k=key: self._activate(k)))
                continue
            self.row_label[key] = Text(parent=self.menu_root, text=names[key], position=(-0.38, y),
                                       origin=(-0.5, 0), scale=1.2, color=hexc("#c9d1e6"))
            Button(parent=self.menu_root, text="-", position=(-0.06, y), scale=(0.045, 0.045),
                   color=hexc("#3b4258"), on_click=(lambda k=key: self._change(k, -1)))
            # the value itself is a button too: clicking it cycles to the next value
            self.row_value[key] = Button(parent=self.menu_root, text="", position=(0.16, y), scale=(0.34, 0.045),
                                         color=hexc("#2a3042"), on_click=(lambda k=key: self._change(k, +1)))
            Button(parent=self.menu_root, text="+", position=(0.38, y), scale=(0.045, 0.045),
                   color=hexc("#3b4258"), on_click=(lambda k=key: self._change(k, +1)))
        Text(parent=self.menu_root, origin=(0, 0), position=(0, -0.40), scale=0.85, color=hexc("#9aa7c7"),
             text="UP/DOWN move   LEFT/RIGHT change   ENTER select   ESC quit")
        self.menu_root_pos = {k: self._row_y(k) for k in ROWS}
        # ---------- Characters page (replaces the main menu while open)
        self.char_root = Entity(parent=ui, enabled=False)
        Text(parent=self.char_root, text="CHARACTERS", position=(0, 0.40), origin=(0, 0), scale=2.4,
             color=hexc("#ffcc1f"))
        Text(parent=self.char_root, text="choose your player", position=(0, 0.34), origin=(0, 0), scale=1.1,
             color=hexc("#9aa7c7"))
        self.char_img = Entity(parent=self.char_root, model="quad", position=(0, 0.06), scale=(0.52, 0.52))
        self.char_robot = Entity(parent=self.char_root, position=(0, 0.06), enabled=False)  # UI robot placeholder
        Entity(parent=self.char_robot, model="quad", color=hexc("#8fa3c9"), scale=(0.26, 0.24), y=-0.04)
        for sx in (-1, 1):
            Entity(parent=self.char_robot, model="circle", color=hexc("#ffffff"), scale=0.07, position=(0.06 * sx, 0, -0.01))
            Entity(parent=self.char_robot, model="circle", color=hexc("#101010"), scale=0.035, position=(0.06 * sx, 0, -0.02))
        Entity(parent=self.char_robot, model="quad", color=hexc("#5c6a8a"), scale=(0.015, 0.1), y=0.13)
        Entity(parent=self.char_robot, model="circle", color=hexc("#ff4040"), scale=0.04, y=0.19)
        # paired enemy: about 40% of the player's size, to the right of the player and below the Next button
        self.enemy_pos = (0.45, -0.12)
        self.enemy_size = 0.52 * 0.4
        self.enemy_img = Entity(parent=self.char_root, model="quad", position=self.enemy_pos,
                                scale=(self.enemy_size, self.enemy_size))
        self.enemy_circle = Entity(parent=self.char_root, model="circle", color=hexc("#ff8a1f"),
                                   position=self.enemy_pos, scale=self.enemy_size, enabled=False)
        self.enemy_label = Text(parent=self.char_root, text="", position=(self.enemy_pos[0], -0.25),
                                origin=(0, 0), scale=1.0, color=hexc("#ffb347"))
        self.char_name = Text(parent=self.char_root, text="", position=(0, -0.24), origin=(0, 0), scale=2.4,
                              color=color.white)
        self.char_note = Text(parent=self.char_root, text="", position=(0, -0.30), origin=(0, 0), scale=1.0,
                              color=hexc("#9aa7c7"))
        Button(parent=self.char_root, text="Prev", position=(-0.42, 0.06), scale=(0.16, 0.07),
               color=hexc("#3b4258"), on_click=lambda: self._cycle_player(-1))
        Button(parent=self.char_root, text="Next", position=(0.42, 0.06), scale=(0.16, 0.07),
               color=hexc("#3b4258"), on_click=lambda: self._cycle_player(+1))
        Button(parent=self.char_root, text="Back", position=(0, -0.38), scale=(0.3, 0.055),
               color=hexc("#2f7de1"), on_click=lambda: self.show_menu())
        Text(parent=self.char_root, origin=(0, 0), position=(0, -0.45), scale=0.85, color=hexc("#9aa7c7"),
             text="LEFT/RIGHT change   ENTER or ESC back")
        self._refresh_menu()
        self._refresh_chars()

    def _refresh_menu(self):
        v = self.row_value
        v["policy"].text = POLICIES[self.policy_i][1]
        v["seed"].text = str(self.seed)
        v["speed"].text = f"{SPEEDS[self.speed_i][0]} ({SPEEDS[self.speed_i][1]} steps/s)"
        v["trail"].text = "On" if self.trail_on else "Off"
        v["chaser"].text = "On" if self.chaser_on else "Off"
        self.hl.y = self._row_y(ROWS[self.row_i])
        for i, key in enumerate(ROWS):
            if key in self.row_label:
                self.row_label[key].color = color.white if i == self.row_i else hexc("#c9d1e6")

    # characters page ----------------------------------------------
    def _refresh_chars(self):
        name = PLAYERS[self.player_i]
        path = find_character_file(CHARACTERS[name]["file"])
        if path:
            self.char_img.texture = load_texture(path)
            self.char_img.color = color.white
            self.char_img.enabled, self.char_robot.enabled = True, False
            self.char_note.text = f"{self.player_i + 1} / {len(PLAYERS)}   -   your player"
        else:
            self.char_img.enabled, self.char_robot.enabled = False, True
            self.char_note.text = (f"{self.player_i + 1} / {len(PLAYERS)}   -   image missing, "
                                   "the placeholder Robot is used")
        self.char_name.text = name
        # the paired enemy, straight from the CHARACTERS table (display name + file)
        ename, efile = enemy_for(name)
        epath = find_character_file(efile)
        if epath:
            self.enemy_img.texture = load_texture(epath)
            self.enemy_img.color = color.white
            self.enemy_img.enabled, self.enemy_circle.enabled = True, False
        else:
            warn(f"enemy '{ename}' (chaser for '{name}'): file '{efile}' not found in assets/characters/, "
                 "using a plain orange sphere")
            self.enemy_img.enabled, self.enemy_circle.enabled = False, True
        self.enemy_label.text = f"Enemy: {ename}"

    def _cycle_player(self, d):
        """Prev / Next: the shown character becomes the player character right away."""
        self.player_i = (self.player_i + d) % len(PLAYERS)
        self._make_visuals()
        self._refresh_chars()
        self._play_player_sound()

    def _stop_sound(self):
        if self._sound is not None:
            self._sound.stop()           # stops the clip and destroys the Audio entity
            self._sound = None

    def _play_player_sound(self):
        """Play the selected player's sound once; the previous sound is stopped first (no overlap)."""
        self._stop_sound()
        name = PLAYERS[self.player_i]
        rel = CHARACTERS[name].get("sound")
        path = find_asset_file(rel) if rel else None
        if not path:
            warn(f"player '{name}': sound file '{rel}' not found, no sound played")
            return
        try:
            self._sound = Audio(Path(path), volume=VOLUME, loop=False, autoplay=True)
        except Exception as exc:  # a broken audio setup must never stop the game
            self._sound = None
            warn(f"player '{name}': could not play '{rel}' ({exc})")

    def show_characters(self):
        self.mode = "characters"
        self.menu_root.enabled = False
        self.char_root.enabled = True
        self._refresh_chars()

    # menu actions -----------------------------------------------
    def _change(self, key, d):
        if key == "policy":
            self.policy_i = (self.policy_i + d) % len(POLICIES)
        elif key == "seed":
            self.seed = max(0, self.seed + d * (10 if held_keys["shift"] else 1))
        elif key == "speed":
            self.speed_i = (self.speed_i + d) % len(SPEEDS)
        elif key == "trail":
            self.trail_on = not self.trail_on
        elif key == "chaser":
            self.chaser_on = not self.chaser_on
        self.row_i = ROWS.index(key)
        self._refresh_menu()

    def _activate(self, key):
        if key == "start":
            self.start_game()
        elif key == "quit":
            application.quit()
        elif key == "characters":
            self.show_characters()
        else:
            self._change(key, +1)

    # ------------------------------------------------------------ HUD
    def _build_hud(self):
        self.hud_root = Entity(parent=camera.ui, enabled=False)
        self.hud = Text(parent=self.hud_root, position=(-0.86, 0.47), origin=(-0.5, 0.5), scale=1.25,
                        color=color.white, text="")
        self.banner_bg = Entity(parent=self.hud_root, model="quad", color=color.rgba32(10, 12, 18, 200),
                                scale=(1.05, 0.3), position=(0, 0.06), enabled=False)
        self.banner = Text(parent=self.hud_root, position=(0, 0.1), origin=(0, 0), scale=3.6, text="",
                           color=color.white, enabled=False)
        self.banner_sub = Text(parent=self.hud_root, position=(0, 0.015), origin=(0, 0), scale=1.4, text="",
                               color=hexc("#c9d1e6"), enabled=False)
        self.center_msg = Text(parent=self.hud_root, position=(0, 0.1), origin=(0, 0), scale=3, text="",
                               color=hexc("#ffcc1f"), enabled=False)
        Text(parent=self.hud_root, position=(0.86, -0.46), origin=(0.5, 0), scale=0.9, color=hexc("#9aa7c7"),
             text="SPACE next seed   N next policy   ESC menu   drag = orbit   scroll = zoom")

    def _update_hud(self):
        self.hud.text = (f"Policy: {POLICIES[self.policy_i][1]}\n"
                         f"Seed:   {self.seed}\n"
                         f"Steps:  {self.steps}\n"
                         f"Reward: {self.total:g}\n"
                         f"Fuel:   {self.fuel}/{E.MAX_FUEL}\n"
                         f"Coins:  {bin(self.mask).count('1')}/{len(E.COLLECTIBLES)}")

    # ------------------------------------------------------------ mode switches
    def show_menu(self):
        self._stop_sound()
        self.mode = "menu"
        self._clear_episode()
        self.dim.enabled = True
        self.menu_root.enabled = True
        self.char_root.enabled = False
        self.hud_root.enabled = False
        self._refresh_menu()

    def start_game(self):
        self._stop_sound()
        key = POLICIES[self.policy_i][0]
        self.menu_root.enabled = False
        self.char_root.enabled = False
        self.dim.enabled = False
        self.hud_root.enabled = True
        self.banner.enabled = self.banner_sub.enabled = self.banner_bg.enabled = False
        self._clear_episode()
        if policy_ready(key):
            self._begin_episode()
        else:
            # show "Training..." for a couple of frames, then train once (cached for later)
            self.mode = "training"
            self.center_msg.text = f"Training {POLICIES[self.policy_i][1]}..."
            self.center_msg.enabled = True
            self.hud.text = ""
            self._train_at = pytime.perf_counter() + 0.15

    def _begin_episode(self):
        """Reset the env with this seed and start stepping live."""
        key = POLICIES[self.policy_i][0]
        agent = get_policy(key)
        self.center_msg.enabled = False
        self.agent_act = agent.act
        self.env = E.FuelNavigatorEnv(seed=self.seed)   # fresh env with the chosen seed, as in evaluation
        self.state = self.env.reset()
        row, col, self.fuel, self.mask = self.env.decode(self.state)
        self.steps, self.total, self.outcome = 0, 0.0, None
        self.cells = [(row, col)]
        self.anim = None
        self.board.reset_coins()
        self.agent_vis.position = cell_pos(row, col)
        self.next_step_at = pytime.perf_counter() + 0.5
        self.mode = "play"
        self._update_hud()

    def _clear_episode(self):
        for d, _ in self.trail:
            destroy(d)
        self.trail = []
        self.anim = None
        self.outcome = None
        self.chaser_vis.enabled = False
        self.banner.enabled = self.banner_sub.enabled = self.center_msg.enabled = False
        self.banner_bg.enabled = False
        if self.agent_vis:
            self.agent_vis.position = cell_pos(*E.START)
        self.board.reset_coins()

    # ------------------------------------------------------------ live stepping + animation
    def _do_step(self):
        """One real env.step(agent.act(state)); then start animating the move."""
        a = self.agent_act(self.state)
        prev = self.cells[-1]
        self.state, r, done, info = self.env.step(a)
        self.steps += 1
        self.total += r                      # env's own reward, summed
        row, col, fuel, mask = self.env.decode(self.state)
        self.cells.append((row, col))
        self.anim = {"t": 0.0, "from": prev, "to": (row, col), "fuel": fuel, "mask": mask, "done": done,
                     "outcome": info["outcome"], "k": self.steps}

    def _finish_anim(self):
        an = self.anim
        self.fuel, self.mask = an["fuel"], an["mask"]
        for i in range(len(E.COLLECTIBLES)):
            if self.mask & (1 << i):
                self.board.coins[i].enabled = False
        if self.trail_on:
            self._add_trail(an["from"])
        self._update_hud()
        self.anim = None
        if an["done"]:
            self.outcome = an["outcome"]
            self._show_banner()
        else:
            self.next_step_at = pytime.perf_counter() + 0.0

    def _add_trail(self, cell):
        d = Entity(model="sphere", color=hexc("#9fb4ff"), shader=unlit_shader,
                   position=cell_pos(*cell, 0.06), scale=0.16)
        self.trail.append((d, self.steps))

    def _show_banner(self):
        o = self.outcome
        self.banner.text = OUTCOME_TEXT.get(o, str(o))
        self.banner.color = hexc(OUTCOME_COLOR.get(o, "#ffffff"))
        self.banner.enabled = True
        self.banner_bg.enabled = True
        self.banner_sub.text = (f"{self.steps} steps, reward {self.total:g}, "
                                f"coins {bin(self.mask).count('1')}/{len(E.COLLECTIBLES)}\n"
                                "SPACE next seed   N next policy   ESC menu")
        self.banner_sub.enabled = True
        # one line per finished episode on stdout: handy for checking against the evaluation
        print(f"[ursina_app] policy={POLICIES[self.policy_i][0]} seed={self.seed} outcome={o} "
              f"steps={self.steps} reward={self.total:g} fuel={self.fuel} "
              f"coins={bin(self.mask).count('1')}/{len(E.COLLECTIBLES)}", flush=True)
        if self.args.screenshot:
            self.shot_at = pytime.perf_counter() + 0.6
        elif self.args.exit_on_end:
            self.shot_at = pytime.perf_counter() + 0.2

    # ------------------------------------------------------------ per-frame update
    def update(self):
        now = pytime.perf_counter()
        t = now - self.t0
        self.board.animate(t)
        dt = min(0.1, now - getattr(self, "_ft", now))
        self._ft = now
        for car in (self.agent_vis, self.chaser_vis):
            car.moving = False
        if self.mode in ("menu", "characters"):
            self.pivot.rotation_y += 4 * 0.016 * 3  # slow showcase spin behind the menus
            self._tick_cars(dt)
            return
        if self.mode == "training":
            if now >= self._train_at:
                get_policy(POLICIES[self.policy_i][0])
                self._begin_episode()
            self._tick_cars(dt)
            return
        # ---- orbit camera with the mouse (drag with left or right button)
        if held_keys["left mouse"] or held_keys["right mouse"]:
            self.pivot.rotation_y += mouse.velocity[0] * 140
            self.pivot.rotation_x = max(12, min(85, self.pivot.rotation_x - mouse.velocity[1] * 140))
        # ---- stepping
        if self.anim is None and self.outcome is None and now >= self.next_step_at:
            self._do_step()
        if self.anim is not None:
            dur = 1.0 / SPEEDS[self.speed_i][1]
            an = self.anim
            an["t"] += (now - getattr(self, "_last", now)) / dur
            f = min(1.0, an["t"])
            a, b = cell_pos(*an["from"]), cell_pos(*an["to"])
            pos = a + (b - a) * f
            bump = 0.03 * math.sin(math.pi * f)   # a tiny bounce; the car drives, it does not hop
            self.agent_vis.position = pos + Vec3(0, bump, 0)
            self.agent_vis.set_heading(an["from"], an["to"])
            self.agent_vis.moving = an["from"] != an["to"]
            self._move_chaser(an["k"], f)
            if f >= 1.0:
                self.agent_vis.position = b
                self._finish_anim()
        self._last = now
        self._tick_cars(dt)
        # ---- fade the trail
        if self.trail_on:
            for d, k in self.trail:
                age = self.steps - k
                d.alpha = max(0.12, 1.0 - 0.09 * age)
        # ---- headless-friendly exit paths for testing
        if self.shot_at is not None and now >= self.shot_at:
            self.shot_at = None
            if self.args.screenshot:
                base = application.base
                base.win.saveScreenshot(self.args.screenshot)
                print("[ursina_app] screenshot saved:", self.args.screenshot, flush=True)
            application.quit()

    def _move_chaser(self, k, f):
        """Chaser = the agent's own path, CHASE_LAG steps behind. Visual only."""
        if not self.chaser_on or k - CHASE_LAG < 0:
            self.chaser_vis.enabled = False
            return
        i0 = max(0, k - 1 - CHASE_LAG)
        i1 = k - CHASE_LAG
        a, b = cell_pos(*self.cells[i0]), cell_pos(*self.cells[i1])
        self.chaser_vis.position = a + (b - a) * f + Vec3(0, 0.03 * math.sin(math.pi * f) if i0 != i1 else 0, 0)
        self.chaser_vis.set_heading(self.cells[i0], self.cells[i1])
        self.chaser_vis.moving = i0 != i1
        self.chaser_vis.enabled = True

    def _tick_cars(self, dt):
        for car in (self.agent_vis, self.chaser_vis):
            car.tick(dt, self.pivot.rotation_y)

    # ------------------------------------------------------------ keyboard
    def input(self, key):
        if key == "scroll up":
            camera.z = min(-8, camera.z + 1)
        elif key == "scroll down":
            camera.z = max(-30, camera.z - 1)
        if self.mode == "menu":
            self._menu_key(key)
        elif self.mode == "characters":
            if key == "left arrow":
                self._cycle_player(-1)
            elif key == "right arrow":
                self._cycle_player(+1)
            elif key in ("enter", "escape"):
                self.show_menu()
        elif self.mode in ("play", "training"):
            if key == "escape":
                self.show_menu()
            elif key == "space" and self.mode == "play":
                self.seed += 1
                self.start_game()
            elif key == "n" and self.mode == "play":
                self.policy_i = (self.policy_i + 1) % len(POLICIES)
                self.start_game()

    def _menu_key(self, key):
        if key == "up arrow":
            self.row_i = (self.row_i - 1) % len(ROWS)
        elif key == "down arrow":
            self.row_i = (self.row_i + 1) % len(ROWS)
        elif key in ("left arrow", "right arrow"):
            k = ROWS[self.row_i]
            if k in self.row_value:
                self._change(k, -1 if key == "left arrow" else +1)
        elif key == "enter":
            self._activate(ROWS[self.row_i])
        elif key == "escape":
            application.quit()
        self._refresh_menu()


def main():
    ap = argparse.ArgumentParser(description="Fuel Navigator 3D (Ursina)")
    ap.add_argument("--policy", choices=[k for k, _ in POLICIES], default="dp")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--autostart", action="store_true", help="skip the menu and start the game")
    ap.add_argument("--exit-on-end", action="store_true", help="quit shortly after the episode ends")
    ap.add_argument("--screenshot", default=None, help="save a PNG after the episode ends, then quit")
    ap.add_argument("--menu-screenshot", default=None, help="save a PNG of the menu, then quit")
    ap.add_argument("--page", choices=["menu", "characters"], default="menu", help="page to open first")
    args = ap.parse_args()

    app = Ursina(title="Fuel Navigator 3D", borderless=False, vsync=True, development_mode=False)
    application.asset_folder = __import__("pathlib").Path(BASE)
    window.exit_button.visible = False
    window.fps_counter.enabled = False
    game = Game(args)
    if args.page == "characters":
        game.show_characters()
    if args.autostart:
        game.start_game()
    if args.menu_screenshot:
        def shot():
            base = application.base
            base.win.saveScreenshot(args.menu_screenshot)
            print("[ursina_app] menu screenshot saved:", args.menu_screenshot, flush=True)
            application.quit()
        from ursina import invoke
        invoke(shot, delay=2.0)
    app.run()


if __name__ == "__main__":
    main()
