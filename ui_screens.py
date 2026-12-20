"""The two front-end pages of Fuel Navigator (main menu, Characters) plus their shared backdrop and the
showroom car. Presentation only: every action calls back into the Game object (game._activate,
game._change, game._cycle_player, game.show_menu), so the game rules stay in ursina_app.py.

The game passes itself and a small namespace `ctx` with what the pages need from ursina_app.py
(CHARACTERS, PLAYERS, POLICIES, SPEEDS, ROWS, find_character_file, enemy_for, warn, Car, make_player, ...),
which avoids importing ursina_app from here (it usually runs as __main__).
"""
import math
import os
import re

from ursina import Entity, Vec3, camera, color, mouse, time, window
from ursina.shaders import unlit_shader

import ui_kit as K

SAFE = 0.075       # safe-area margin (UI units, the screen is 1.0 high)


def display_name(key):
    """'EyadElmogy' -> 'Eyad Elmogy' (the CHARACTERS key, split at its capitals; never a file name)."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", key)


# ================================================================ backdrop (3D, camera space)
class Backdrop(Entity):
    """Full-screen designed background drawn in camera space behind everything else (so a 3D showroom
    car can stand in front of it while the UI draws on top): gradient + slow-drifting grid + film grain +
    vignette + a soft spot light. Hidden during the game; the board is hidden while it shows."""
    DIST = 60.0

    def __init__(self):
        super().__init__(parent=camera)
        self.layers = {}
        specs = [("gradient", "bg/gradient.png", K.rgba("#FFFFFF"), 0),
                 ("spot", "bg/spot.png", K.rgba("primary", 0.16), 1),
                 ("grid", "bg/grid.png", K.rgba("#FFFFFF", 0.55), 2),
                 ("noise", "bg/noise.png", K.rgba("#FFFFFF", 0.55), 3),
                 ("vignette", "bg/vignette.png", K.rgba("#FFFFFF"), 4)]
        for name, rel, col, order in specs:
            tex = K.ui_texture(rel, filtering="bilinear")
            e = Entity(parent=self, model="quad", texture=tex, color=col if tex else K.rgba("bg"),
                       shader=unlit_shader, z=self.DIST - order * 0.05)
            e.setBin("background", 10 + order)
            e.setDepthWrite(False)
            e.setDepthTest(False)
            e.setLightOff()
            if tex is None and name != "gradient":
                e.enabled = False
            self.layers[name] = e
        self._aspect = None
        self.t = 0.0
        self.spot_ui = (0.36, 0.05, 1.1)    # where the soft light sits (UI coords) and its size
        self.spot_x_fn = None

    def ui_to_cam(self, ux, uy, dist):
        """UI point (x in -aspect/2..aspect/2, y in -0.5..0.5) -> camera-space position at depth dist."""
        hfov, vfov = camera.perspective_lens.getFov()
        return Vec3(ux / (window.aspect_ratio / 2) * dist * math.tan(math.radians(hfov / 2)),
                    uy / 0.5 * dist * math.tan(math.radians(vfov / 2)), dist)

    def ui_unit(self, dist):
        """World size of 1 UI unit at depth dist."""
        _, vfov = camera.perspective_lens.getFov()
        return 2 * dist * math.tan(math.radians(vfov / 2))

    def update(self):
        self.t += time.dt
        a = window.aspect_ratio
        if a != self._aspect:
            self._aspect = a
            for name, e in self.layers.items():
                d = e.z
                u = self.ui_unit(d)
                e.scale = (u * a * 1.04, u * 1.04, 1)
            grid = self.layers["grid"]
            grid.texture_scale = (a * 9, 9)
            noise = self.layers["noise"]
            noise.texture_scale = (a * 4.2, 4.2)
        # slow drift + a little mouse parallax on the grid; the spot breathes very slightly
        mx, my = (mouse.x, mouse.y) if mouse.position is not None else (0, 0)
        g = self.layers["grid"]
        g.texture_offset = (self.t * 0.012 + mx * 0.04, self.t * 0.006 + my * 0.04)
        n = self.layers["noise"]
        n.texture_offset = ((int(self.t * 24) * 0.37) % 1.0, (int(self.t * 24) * 0.61) % 1.0)
        sx, sy, ss = self.spot_ui
        if self.spot_x_fn is not None:
            sx = self.spot_x_fn()
        sp = self.layers["spot"]
        sp.position = self.ui_to_cam(sx, sy, sp.z)
        s = self.ui_unit(sp.z) * ss * (1 + 0.02 * math.sin(self.t * 0.9))
        sp.scale = (s, s, 1)


class Showroom(Entity):
    """The selected player's car on a turntable, in camera space in front of the backdrop. Uses the game's
    own Car class (built from primitives) with no rider: the portrait above it is the driver."""
    DIST = 9.0

    def __init__(self, backdrop, ctx):
        super().__init__(parent=camera)
        self.backdrop, self.ctx = backdrop, ctx
        self.holder = Entity(parent=self)
        self.turn = Entity(parent=self.holder)
        self.car = None
        self.player = None
        self.ui_pos = (0.36, -0.215)
        self.ui_len = 0.30          # car length on screen, UI units
        self.ui_x_fn = None         # callable giving the hero centre x (follows the right screen edge)
        self.floor = Entity(parent=self, model="quad", texture=K.ui_texture("bg/spot.png", "bilinear"),
                            color=K.rgba("#000000", 0.75), shader=unlit_shader, double_sided=True)
        self.floor.setBin("background", 40)
        self.floor.setDepthWrite(False)
        self.floor.setLightOff()
        self.ring = Entity(parent=self, model="quad", texture=K.ui_texture("shapes/ring.png", "mipmap"),
                           color=K.rgba("primary", 0.35), shader=unlit_shader, double_sided=True)
        self.ring.setBin("background", 41)
        self.ring.setDepthWrite(False)
        self.ring.setLightOff()

    def set_player(self, name):
        if name == self.player and self.car is not None:
            return
        self.player = name
        if self.car is not None:
            from ursina import destroy
            destroy(self.car)
        rider = Entity()          # empty rider: the showroom car is shown without the sprite
        rider.rider_kind = "none"
        self.car = self.ctx.Car("#2f6fe0", rider)
        self.car.parent = self.turn
        self.car.position = (0, 0, 0)
        self.car.rotation = (0, 0, 0)
        self.car.scale = 1.0

    def update(self):
        if self.car is None:
            return
        d = self.DIST
        u = self.backdrop.ui_unit(d)
        if self.ui_x_fn is not None:
            self.ui_pos = (self.ui_x_fn(), self.ui_pos[1])
        self.holder.position = self.backdrop.ui_to_cam(self.ui_pos[0], self.ui_pos[1], d)
        self.holder.rotation = (-22, 0, 0)       # tilt the turntable towards the camera (three-quarter view)
        self.holder.scale = u * self.ui_len
        self.turn.rotation_y += 22 * time.dt
        # floor shadow + accent ring lie flat under the car (in the holder's tilted plane)
        for e, k in ((self.floor, 1.25), (self.ring, 1.05)):
            e.parent = self.holder
            e.position = (0, 0.002, 0)
            e.rotation = (90, 0, 0)
            e.scale = (k, k * 1.0, 1)
        self.floor.y, self.ring.y = 0.001, 0.003


# ================================================================ main menu
class MenuScreen(Entity):
    """Left: wordmark, Start / Characters / Quit, Settings card. Right: hero (driver portrait + showroom).
    Footer: key hints. Every control is reachable with UP/DOWN + LEFT/RIGHT + ENTER (see ROWS)."""

    def __init__(self, game, ctx):
        super().__init__(parent=camera.ui)
        self.game, self.ctx = game, ctx
        a = window.aspect_ratio
        # anchors at the screen edges (Ursina re-scales direct camera.ui children's x on resize)
        self.al = Entity(parent=self, x=-a / 2)      # left / right screen-edge anchors (kept in sync with
        self.ar = Entity(parent=self, x=a / 2)       # window.aspect_ratio in update(), so resizing works)
        x0 = SAFE + 0.01                       # column left edge, relative to the left anchor
        self.col_w = 0.64
        L = self.al
        # ---- wordmark
        K.Slice(L, "rr", 0.046, 0.007, 0.0035, col="accent", position=(x0 + 0.023, 0.428))
        self.wordmark = K.Tracked(L, "FUEL NAVIGATOR", "display", "title", "text", tracking=0.07,
                                  origin_x=-0.5, position=(x0 - 0.003, 0.372))
        K.text(L, "Live reinforcement-learning route planner", "body_medium", "body", "muted",
               position=(x0, 0.318))
        # ---- primary actions
        self.focus = K.FocusGlide(L, col="surface2", alpha=0.0, z=0.02)   # glide target for settings rows
        bw, bh = 0.44, 0.074
        bx = x0 + bw / 2
        self.buttons = {
            "start": K.Button(L, bw, bh, "START", lambda: game._activate("start"), "primary",
                              position=(bx, 0.205)),
            "characters": K.Button(L, bw, bh, "CHARACTERS", lambda: game._activate("characters"), "secondary",
                                   position=(bx, 0.115)),
            "quit": K.Button(L, bw, bh, "QUIT", lambda: game._activate("quit"), "ghost", trail_icon=False,
                             position=(bx, 0.025)),
        }
        # ---- settings card
        top, bottom = -0.04, -0.44
        cw, ch = self.col_w, top - bottom
        cx, cy = x0 + cw / 2, (top + bottom) / 2
        self.card = K.Panel(L, cw, ch, r=0.024, col="surface", alpha=0.92, position=(cx, cy), z=0.05)
        K.Tracked(L, "SETTINGS", "display_semi", "caption", "muted", tracking=0.22, position=(x0 + 0.034, top - 0.038))
        K.KeyHint(L, [(["left", "right"], "change")], origin_x=0.5, position=(x0 + cw - 0.034, top - 0.038))
        K.Slice(L, "rr", cw - 0.068, 0.0025, 0.001, col="line", position=(cx, top - 0.07), z=0.04)
        self.rows = {}
        self.row_label, self.row_sub = {}, {}
        row_keys = ["policy", "seed", "speed", "trail", "chaser"]
        names = {"policy": "Policy", "seed": "Seed", "speed": "Speed", "trail": "Path trail", "chaser": "Chaser"}
        y = top - 0.114
        self.row_geom = {}
        ctrl_right = x0 + cw - 0.034
        for key in row_keys:
            self.row_geom[key] = (cx, y, cw - 0.03, 0.056)
            self.row_label[key] = K.text(L, names[key], "body_semi", "body", "#C9D1E6", position=(x0 + 0.034, y + 0.008))
            self.row_sub[key] = K.text(L, "", "body", "micro", "muted", position=(x0 + 0.034, y - 0.0145))
            y -= 0.062
        g = self.row_geom
        pol_names = {"dp": "DP", "qlearning": "Q-learning", "reinforce": "REINFORCE"}
        sw = 0.38
        self.rows["policy"] = K.Segmented(L, sw, 0.042, [pol_names.get(k, n) for k, n in ctx.POLICIES],
                                          game.policy_i, lambda i: self._set("policy", i),
                                          position=(ctrl_right - sw / 2, g["policy"][1]))
        self.rows["seed"] = K.Stepper(L, 0.22, 0.042, str(game.seed), lambda d: game._change("seed", d),
                                      position=(ctrl_right - 0.11, g["seed"][1]))
        self.rows["speed"] = K.Segmented(L, sw, 0.042, [n for n, _ in ctx.SPEEDS], game.speed_i,
                                         lambda i: self._set("speed", i),
                                         position=(ctrl_right - sw / 2, g["speed"][1]))
        tw = 0.066
        tx = ctrl_right - 0.09 - tw / 2 + 0.0
        self.rows["trail"] = K.Toggle(L, tw, 0.034, game.trail_on, lambda: game._change("trail", +1),
                                      position=(tx, g["trail"][1]))
        self.rows["chaser"] = K.Toggle(L, tw, 0.034, game.chaser_on, lambda: game._change("chaser", +1),
                                       position=(tx, g["chaser"][1]))
        # ---- hero (right side): driver portrait over the showroom turntable
        R = self.ar
        self.hero_x = -(SAFE + 0.42)                     # hero centre, relative to the right anchor
        hx = self.hero_x
        K.Tracked(R, "YOUR DRIVER", "display_semi", "caption", "muted", tracking=0.24, origin_x=0,
                  position=(hx, 0.428))
        self.portrait = Entity(parent=R, model=K.feather_quad(0.30), position=(hx, 0.15, 0.01), scale=0.50,
                               double_sided=True)
        self.robot = _robot_badge(R, (hx, 0.15))
        self.name_t = K.Tracked(R, "", "display", "heading", "text", tracking=0.08, origin_x=0,
                              position=(hx, -0.335))
        self.vs = K.text(R, "", "body_medium", "caption", "muted", origin=(0, 0), position=(hx + 0.008, -0.383))
        self.vs_dot = K.icon(R, "circle", 0.011, "danger", position=(hx, -0.383))
        K.KeyHint(R, [(["up", "down"], "move"), (["left", "right"], "change"), (["ENTER"], "select"),
                      (["ESC"], "quit")], origin_x=0.5, position=(-SAFE - 0.004, -0.452))
        self.refresh(snap=True)

    def update(self):
        a = window.aspect_ratio
        self.al.x, self.ar.x = -a / 2, a / 2

    def hero_ui_x(self):
        return window.aspect_ratio / 2 + self.hero_x

    def _set(self, key, i):
        """Mouse pick on a segmented control: step the setting with the game's own _change() until it matches."""
        g = self.game
        cur = g.policy_i if key == "policy" else g.speed_i
        n = len(self.ctx.POLICIES) if key == "policy" else len(self.ctx.SPEEDS)
        for _ in range((i - cur) % n):
            g._change(key, +1)

    def refresh(self, snap=False):
        g, ctx = self.game, self.ctx
        self.rows["policy"].set_index(g.policy_i)
        self.rows["speed"].set_index(g.speed_i)
        self.rows["seed"].value.text = str(g.seed)
        self.rows["trail"].set(g.trail_on)
        self.rows["chaser"].set(g.chaser_on)
        self.row_sub["policy"].text = ctx.POLICIES[g.policy_i][1]
        self.row_sub["seed"].text = "SHIFT for steps of 10"
        n, sps = ctx.SPEEDS[g.speed_i]
        self.row_sub["speed"].text = f"{sps} steps per second"
        self.row_sub["trail"].text = "dots on visited cells"
        self.row_sub["chaser"].text = "paired enemy follows 3 steps behind"
        focused = ctx.ROWS[g.row_i]
        for key, b in self.buttons.items():
            b.focused = key == focused
        for key, w in self.rows.items():
            w.focused = key == focused
            self.row_label[key].color = K.rgba("text") if key == focused else K.rgba("#C9D1E6")
        if focused in self.row_geom:
            self.focus.go(*self.row_geom[focused], snap=snap)
            self.focus.body.alpha = 1.0
        else:
            self.focus.hide()
        # hero
        name = ctx.PLAYERS[g.player_i]
        self.name_t.text = display_name(name).upper()
        ename, _ = ctx.enemy_for(name)
        self.vs.text = "VS  " + display_name(ename)
        self.vs_dot.x = self.hero_x + 0.008 - self.vs.width / 2 - 0.016
        tex = ctx.ui_portrait(name)
        self.portrait.enabled = tex is not None
        self.robot.enabled = tex is None
        if tex is not None:
            self.portrait.texture = tex
            self.portrait.color = color.white
        short = {"dp": "DP", "qlearning": "Q-learning", "reinforce": "REINFORCE"}
        self.buttons["start"].hint.text = f"{short.get(ctx.POLICIES[g.policy_i][0], '')}  /  seed {g.seed}"
        self.buttons["characters"].hint.text = display_name(name)


def _robot_badge(parent, pos):
    """The placeholder Robot drawn flat for the UI (used when a player PNG is missing)."""
    root = Entity(parent=parent, position=(pos[0], pos[1], 0.0), enabled=False)
    K.Slice(root, "rr", 0.26, 0.24, 0.04, col="#8fa3c9", position=(0, -0.04))
    for sx in (-1, 1):
        K.icon(root, "circle", 0.07, "#ffffff", position=(0.06 * sx, -0.02), z=-0.01)
        K.icon(root, "circle", 0.035, "#101010", position=(0.06 * sx, -0.02), z=-0.02)
    Entity(parent=root, model="quad", color=K.rgba("#5c6a8a"), scale=(0.015, 0.1), y=0.13)
    K.icon(root, "circle", 0.04, "#ff4040", position=(0, 0.19))
    return root


# ================================================================ Characters page
class RoundButton(K.Clickable):
    """Circular icon button (prev / next / back)."""

    def __init__(self, parent, d, direction, on_click, position=(0, 0)):
        super().__init__(parent, d, d, on_click, position)
        self.d = d
        self.glow = K.icon(self, "circle", d * 1.5, "accent", position=(0, 0), z=0.006, alpha=0.0)
        self.glow.texture = K.ui_texture("bg/spot.png", "bilinear")
        self.body = K.icon(self, "circle", d, "surface2", position=(0, 0), z=0.004)
        self.edge = K.icon(self, "ring", d, "line", position=(0, 0), z=0.003)
        self.arrow = K.icon(self, "chevron", d * 0.46, "text", K.ARROW_ROT[direction],
                            position=(0.004 if direction == "right" else -0.004, 0), z=-0.002)
        self._k = 0.0
        self.flash = 0.0

    def update(self):
        self.flash = max(0.0, self.flash - time.dt * 4)
        self._k = K.approach(self._k, 1.0 if (self.hover or self.flash > 0) else 0.0)
        self.body.color = K.mix(K.rgba("surface2"), K.rgba("accent"), self._k)
        self.arrow.color = K.mix(K.rgba("text"), K.rgba("ink"), self._k)
        self.edge.color = K.mix(K.rgba("line"), K.rgba("accent"), self._k)
        self.glow.alpha = 0.45 * self._k
        s = K.approach(self.scale_x, 0.94 if self.pressed else (1.06 if self.hover else 1.0), 0.045)
        self.scale = (s, s, 1)


class CharactersScreen(Entity):
    def __init__(self, game, ctx):
        super().__init__(parent=camera.ui)
        self.game, self.ctx = game, ctx
        a = window.aspect_ratio
        self.al = Entity(parent=self, x=-a / 2)      # left / right screen-edge anchors (kept in sync with
        self.ar = Entity(parent=self, x=a / 2)       # window.aspect_ratio in update(), so resizing works)
        L, R = self.al, self.ar
        # ---- top bar: back button, title
        self.back_btn = K.Button(L, 0.17, 0.056, "BACK", lambda: game.show_menu(), "ghost", lead_icon="left",
                             trail_icon=False, size="body", position=(SAFE + 0.01 + 0.085, 0.418))
        K.Tracked(self, "CHARACTERS", "display", "heading", "text", tracking=0.16, origin_x=0, position=(0, 0.43))
        K.text(self, "Choose your driver. The pick applies right away.", "body_medium", "caption", "muted",
               origin=(0, 0), position=(0, 0.383))
        # ---- side previews (previous / next player, dimmed)
        self.side = {}
        for d in (-1, 1):
            e = Entity(parent=self, model=K.feather_quad(0.3), position=(0.31 * d, 0.0, 0.08), scale=0.25,
                       double_sided=True)
            self.side[d] = e
        # ---- main card
        cw, chh, cy = 0.46, 0.63, -0.035
        self.card_y = cy
        top = cy + 0.33
        self.glow = K.Slice(self, "glow", cw, chh, 0.03, spread=0.07, col="accent", alpha=0.22,
                            position=(0, top - chh / 2), z=0.06)
        self.card = K.Panel(self, cw, chh, r=0.03, col="surface", alpha=1.0, border="accent", border_alpha=0.55,
                            position=(0, top - chh / 2), z=0.05)
        self.spot = K.icon(self, "circle", 0.5, "primary", position=(0, cy + 0.09), z=0.045, alpha=0.18)
        self.spot.texture = K.ui_texture("bg/spot.png", "bilinear")
        self.portrait = Entity(parent=self, model="quad", position=(0, cy + 0.092, 0.02), scale=0.44)
        self.robot = _robot_badge(self, (0, cy + 0.09))
        K.Slice(self, "rr", cw, 0.0025, 0.001, col="line", position=(0, cy - 0.13), z=0.03)
        self.role = K.Tracked(self, "", "display_semi", "micro", "accent", tracking=0.3, origin_x=0,
                              position=(0, cy - 0.16))
        self.name_t = K.Tracked(self, "", "display", "heading", "text", tracking=0.08, origin_x=0,
                              position=(0, cy - 0.206))
        self.note = K.text(self, "", "body_medium", "micro", "muted", origin=(0, 0), position=(0, cy - 0.243))
        self.dots = K.Dots(self, len(ctx.PLAYERS), game.player_i, position=(0, cy - 0.266))
        # ---- prev / next
        self.prev = RoundButton(self, 0.084, "left", lambda: game._cycle_player(-1), position=(-0.47, cy))
        self.next = RoundButton(self, 0.084, "right", lambda: game._cycle_player(+1), position=(0.47, cy))
        # ---- VS card (the paired enemy), anchored to the right edge
        vw, vh = 0.22, 0.36
        vx = -(SAFE + 0.01 + vw / 2)
        self.vs_card = K.Panel(R, vw, vh, r=0.024, col="surface", alpha=0.95, border="danger", border_alpha=0.45,
                               position=(vx, cy - 0.02), z=0.05)
        badge = K.icon(R, "circle", 0.064, "danger", position=(vx, cy - 0.02 + vh / 2), z=0.02)
        K.Tracked(R, "VS", "display", "caption", "#FFFFFF", tracking=0.06, origin_x=0,
                  position=(vx, cy - 0.02 + vh / 2 - 0.002), z=0.0)
        self.enemy_img = Entity(parent=R, model="quad", position=(vx, cy + 0.02, 0.02), scale=0.2)
        self.enemy_circle = K.icon(R, "circle", 0.15, "#ff8a1f", position=(vx, cy + 0.02), z=0.02)
        self.enemy_circle.enabled = False
        K.Slice(R, "rr", vw, 0.0025, 0.001, col="line", position=(vx, cy - 0.09), z=0.03)
        K.Tracked(R, "CHASER", "display_semi", "micro", "danger", tracking=0.3, origin_x=0,
                  position=(vx, cy - 0.115))
        self.enemy_label = K.text(R, "", "body_semi", "caption", "text", origin=(0, 0), position=(vx, cy - 0.15))
        self.vs_x, self.vs_w = vx, vw
        self._enemy_scale = self.enemy_label.scale_x
        # ---- footer
        K.KeyHint(self, [(["left", "right"], "change driver"), (["ENTER", "ESC"], "back")],
                  origin_x=0, position=(0, -0.452))
        self.refresh()

    def layout_for_aspect(self):
        """Hide the side previews when the VS card would touch them (narrow windows)."""
        a = window.aspect_ratio
        vs_left = a / 2 + self.vs_x - 0.12
        for d, e in self.side.items():
            e.visible = (0.47 + 0.042 + 0.02) < vs_left and self.side_tex.get(d) is not None

    def refresh(self):
        g, ctx = self.game, self.ctx
        n = len(ctx.PLAYERS)
        name = ctx.PLAYERS[g.player_i]
        tex = ctx.ui_portrait(name)
        self.portrait.enabled = tex is not None
        self.robot.enabled = tex is None
        if tex is not None:
            self.portrait.texture = tex
            self.portrait.color = color.white
        self.name_t.text = display_name(name).upper()
        self.role.text = f"PLAYER  {g.player_i + 1} / {n}"
        self.note.text = "" if tex is not None else "Image missing: the placeholder Robot is used"
        self.dots.index = g.player_i
        self.dots.y = self.card_y - (0.284 if tex is None else 0.266)
        self.side_tex = {}
        for d, e in self.side.items():
            other = ctx.PLAYERS[(g.player_i + d) % n]
            t = ctx.ui_portrait(other)
            self.side_tex[d] = t
            if t is not None:
                e.texture = t
                e.color = K.rgba("#7D8AAD", 0.33)
        self.layout_for_aspect()
        # the paired enemy, straight from the CHARACTERS table (display name + file)
        ename, efile = ctx.enemy_for(name)
        epath = ctx.find_character_file(efile)
        if epath:
            self.enemy_img.texture = ctx.ui_portrait_file(efile, epath)
            self.enemy_img.color = color.white
            self.enemy_img.enabled, self.enemy_circle.enabled = True, False
        else:
            ctx.warn(f"enemy '{ename}' (chaser for '{name}'): file '{efile}' not found in assets/characters/, "
                     "using a plain orange sphere")
            self.enemy_img.enabled, self.enemy_circle.enabled = False, True
        self.enemy_label.text = f"Enemy: {display_name(ename)}"
        need = K.text_width(self.enemy_label.text, "body_semi", "caption")
        fit = (self.vs_w - 0.026) / max(need, 1e-6)                         # shrink long names to fit the card
        self.enemy_label.scale = self._enemy_scale * min(1.0, fit)

    def update(self):
        a = window.aspect_ratio
        self.al.x, self.ar.x = -a / 2, a / 2
        self.layout_for_aspect()
