from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
from matplotlib.widgets import Button, Slider


@dataclass
class TrialResult:
    mode: str
    trial: int
    mass_red: float
    mass_blue: float
    v_red_final: float
    v_blue_final: float
    p_initial: float
    p_final: float
    percent_error: float


class CollisionLab:
    TRACK_LENGTH = 2.0
    TRACK_WIDTH = 0.34
    CART_LENGTH = 0.16
    CART_WIDTH = 0.09

    MASS_KG = 0.720
    G = 9.81

    SENSOR_NOISE_STD = 0.006
    ELASTIC_E_MEAN = 0.92
    ELASTIC_E_STD = 0.015
    SPRING_E_MEAN = 0.080
    SPRING_E_STD = 0.005
    EXPLOSION_RELEASE_DELAY = 0.08
    WALL_DAMPING = 0.12

    TABLE_VISIBLE_ROWS = 18
    MODE_COLORS = {
        "Elastic": "#e8f3ff",
        "Inelastic": "#f7efe6",
        "Explosive": "#f2ecff",
    }

    def __init__(self) -> None:
        self.rng = np.random.default_rng(10)
        self.dt = 0.005

        self.mode: str | None = None
        self.running = False
        self.stuck = False
        self.t = 0.0

        self.mass_red = self.MASS_KG
        self.mass_blue = self.MASS_KG

        self.red_x = 0.35
        self.blue_x = 1.10
        self.red_y = 0.17
        self.blue_y = 0.17
        self.red_v = 0.0
        self.blue_v = 0.0

        self.pending_explosion = False
        self.explosion_red_speed = 0.0
        self.explosion_blue_speed = 0.0

        self.event_happened = False
        self.post_event_captured = False
        self.collision_time = -1.0

        self.p_initial = 0.0
        self.v_red_measured_final = 0.0
        self.v_blue_measured_final = 0.0

        self.results: dict[str, list[TrialResult]] = {
            "Elastic": [],
            "Inelastic": [],
            "Explosive": [],
        }

        self.auto_active = False
        self.auto_queue: list[dict[str, float | str]] = []
        self.auto_wait_frames = 0

        self.time_hist: list[float] = []
        self.red_x_hist: list[float] = []
        self.blue_x_hist: list[float] = []
        self.red_v_hist: list[float] = []
        self.blue_v_hist: list[float] = []
        self.table_dirty = True

        self._build_ui()

    def _build_ui(self) -> None:
        self.fig = plt.figure(figsize=(15.4, 10.2), facecolor="#eff3f8")
        manager = self.fig.canvas.manager
        if manager is not None:
            manager.set_window_title("LAB 10M1 - Collisions (2D + Real-time Graphs)")

        self.fig.subplots_adjust(
            left=0.065,
            right=0.695,
            top=0.95,
            bottom=0.31,
            hspace=0.46,
        )

        self.ax_scene = self.fig.add_subplot(3, 1, 1)
        self.ax_pos = self.fig.add_subplot(3, 1, 2)
        self.ax_vel = self.fig.add_subplot(3, 1, 3)
        self.ax_table = self.fig.add_axes((0.745, 0.05, 0.245, 0.90))

        self._build_scene()
        self._build_graphs()
        self._build_table()

        self._build_equation_overlay()
        self._build_controls()
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    def _build_table(self) -> None:
        self.ax_table.set_axis_off()
        self.ax_table.add_patch(
            Rectangle(
                (0.0, 0.0),
                1.0,
                1.0,
                transform=self.ax_table.transAxes,
                facecolor="#f7f9fd",
                edgecolor="#cfd8e6",
                linewidth=1.2,
                zorder=-10,
            )
        )
        self.ax_table.text(
            0.03,
            0.985,
            "LAB 10M1 Trial Table",
            transform=self.ax_table.transAxes,
            ha="left",
            va="top",
            fontsize=11,
            weight="bold",
            color="#1f2937",
        )
        self.table_meta_text = self.ax_table.text(
            0.03,
            0.955,
            "Mass: 0.720 kg each | noise: 0.006 m/s | e: 0.92 | springE: 0.08 J",
            transform=self.ax_table.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            color="#4b5563",
        )

        columns = ["Mode", "Tr", "mR", "mB", "vR_f", "vB_f", "p_i", "p_f", "err%"]
        empty_rows = [["" for _ in columns] for _ in range(self.TABLE_VISIBLE_ROWS)]
        self.results_table = self.ax_table.table(
            cellText=empty_rows,
            colLabels=columns,
            cellLoc="center",
            colLoc="center",
            colWidths=[0.15, 0.07, 0.09, 0.09, 0.13, 0.13, 0.12, 0.12, 0.10],
            bbox=Bbox.from_bounds(0.02, 0.02, 0.96, 0.90),
        )
        self.results_table.auto_set_font_size(False)
        self.results_table.set_fontsize(8.0)

        for col in range(len(columns)):
            header_cell = self.results_table[(0, col)]
            header_cell.set_facecolor("#2f3f59")
            header_cell.set_edgecolor("#cfd8e6")
            header_cell.set_linewidth(0.9)
            header_cell.get_text().set_color("white")
            header_cell.get_text().set_fontweight("bold")

        self._refresh_table()
        self.table_dirty = False

    def _build_equation_overlay(self) -> None:
        self.eq_text = self.fig.text(
            0.075,
            0.303,
            (
                r"$m_A v_{A,i} + m_B v_{B,i} = m_A v_{A,f} + m_B v_{B,f}$"
                "   "
                r"$p = mv$"
                "   "
                r"$\%\,\mathrm{error} = 100\left|\frac{p_f - p_i}{p_i}\right|$"
            ),
            fontsize=10.6,
            ha="left",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "#f8fbff",
                "edgecolor": "#c7d2e5",
                "alpha": 0.96,
            },
        )

    def _build_scene(self) -> None:
        self.ax_scene.set_title("2D Top View of Track", pad=10)
        self.ax_scene.set_xlim(0.0, self.TRACK_LENGTH)
        self.ax_scene.set_ylim(0.0, self.TRACK_WIDTH)
        self.ax_scene.set_xlabel(r"$x\ (\mathrm{m})$")
        self.ax_scene.set_ylabel(r"$y\ (\mathrm{m})$")
        self.ax_scene.set_facecolor("#f8fbff")
        self.ax_scene.grid(color="#d7deea", alpha=0.6, linewidth=0.8)
        for spine in self.ax_scene.spines.values():
            spine.set_color("#b5c1d4")
            spine.set_linewidth(1.0)

        track = Rectangle(
            (0.0, 0.02),
            self.TRACK_LENGTH,
            self.TRACK_WIDTH - 0.04,
            facecolor="#e7edf8",
            edgecolor="#8596b2",
            linewidth=1.5,
        )
        self.ax_scene.add_patch(track)
        self.ax_scene.axhline(
            self.red_y + self.CART_WIDTH / 2,
            color="#9dacbf",
            linestyle="--",
            linewidth=1,
        )

        self.ax_scene.axvline(0.03, color="#566a86", linestyle=":", alpha=0.8)
        self.ax_scene.axvline(
            self.TRACK_LENGTH - 0.03,
            color="#566a86",
            linestyle=":",
            alpha=0.8,
        )
        self.ax_scene.text(
            0.01,
            0.90,
            "Sensor",
            transform=self.ax_scene.transAxes,
            fontsize=9,
            color="#334155",
        )
        self.ax_scene.text(
            0.89,
            0.90,
            "Sensor",
            transform=self.ax_scene.transAxes,
            fontsize=9,
            color="#334155",
        )

        self.red_patch = Rectangle(
            (self.red_x - self.CART_LENGTH / 2, self.red_y - self.CART_WIDTH / 2),
            self.CART_LENGTH,
            self.CART_WIDTH,
            facecolor="#d62728",
            edgecolor="black",
            linewidth=1.2,
        )
        self.blue_patch = Rectangle(
            (self.blue_x - self.CART_LENGTH / 2, self.blue_y - self.CART_WIDTH / 2),
            self.CART_LENGTH,
            self.CART_WIDTH,
            facecolor="#1f77b4",
            edgecolor="black",
            linewidth=1.2,
        )
        self.ax_scene.add_patch(self.red_patch)
        self.ax_scene.add_patch(self.blue_patch)

        self.status_text = self.ax_scene.text(
            0.01,
            0.05,
            "Ready",
            transform=self.ax_scene.transAxes,
            fontsize=10,
            color="#1f2937",
        )
        self.live_text = self.ax_scene.text(
            0.50,
            0.90,
            "",
            transform=self.ax_scene.transAxes,
            ha="center",
            fontsize=9.5,
            color="#1f2937",
        )

    def _build_graphs(self) -> None:
        self.ax_pos.set_title("Position vs Time", pad=8)
        self.ax_pos.set_xlim(0, 6)
        self.ax_pos.set_ylim(0, self.TRACK_LENGTH)
        self.ax_pos.set_xlabel(r"$t\ (\mathrm{s})$")
        self.ax_pos.set_ylabel(r"$x\ (\mathrm{m})$")
        self.ax_pos.set_facecolor("#fbfdff")
        self.ax_pos.grid(color="#d7deea", alpha=0.65, linewidth=0.8)
        for spine in self.ax_pos.spines.values():
            spine.set_color("#b5c1d4")
            spine.set_linewidth(1.0)
        (self.red_pos_line,) = self.ax_pos.plot(
            [], [], color="#d33f49", linewidth=2.0, label=r"Red $x_R(t)$"
        )
        (self.blue_pos_line,) = self.ax_pos.plot(
            [], [], color="#2878b5", linewidth=2.0, label=r"Blue $x_B(t)$"
        )
        self.ax_pos.legend(loc="upper right", frameon=False)

        self.ax_vel.set_title("Velocity vs Time", pad=8)
        self.ax_vel.set_xlim(0, 6)
        self.ax_vel.set_ylim(-1.4, 1.4)
        self.ax_vel.set_xlabel(r"$t\ (\mathrm{s})$")
        self.ax_vel.set_ylabel(r"$v\ (\mathrm{m\,s^{-1}})$")
        self.ax_vel.set_facecolor("#fbfdff")
        self.ax_vel.grid(color="#d7deea", alpha=0.65, linewidth=0.8)
        for spine in self.ax_vel.spines.values():
            spine.set_color("#b5c1d4")
            spine.set_linewidth(1.0)
        (self.red_vel_line,) = self.ax_vel.plot(
            [], [], color="#d33f49", linewidth=2.0, label=r"Red $v_R(t)$"
        )
        (self.blue_vel_line,) = self.ax_vel.plot(
            [], [], color="#2878b5", linewidth=2.0, label=r"Blue $v_B(t)$"
        )
        self.ax_vel.legend(loc="upper right", frameon=False)

    def _build_controls(self) -> None:
        self.sliders: dict[str, Slider] = {}
        self.buttons: dict[str, Button] = {}

        slider_x = 0.09
        slider_w = 0.34
        slider_h = 0.030
        slider_y0 = 0.254
        slider_step = 0.045

        self.sliders["launch"] = Slider(
            self.fig.add_axes((slider_x, slider_y0, slider_w, slider_h)),
            r"Push speed $v_0\,(\mathrm{m\,s^{-1}})$",
            0.25,
            1.40,
            valinit=0.78,
        )
        self.sliders["gap"] = Slider(
            self.fig.add_axes((slider_x, slider_y0 - slider_step, slider_w, slider_h)),
            r"Start distance $d\,(\mathrm{m})$",
            0.20,
            1.00,
            valinit=0.55,
        )
        self.sliders["mu"] = Slider(
            self.fig.add_axes(
                (slider_x, slider_y0 - 2 * slider_step, slider_w, slider_h)
            ),
            r"Friction $\mu$",
            0.0,
            0.05,
            valinit=0.014,
        )

        for slider, color in (
            (self.sliders["launch"], "#93c5fd"),
            (self.sliders["gap"], "#86efac"),
            (self.sliders["mu"], "#f9a8d4"),
        ):
            slider.poly.set_facecolor(color)
            slider.track.set_facecolor("#dce4f0")
            slider.vline.set_color("#334155")
            slider.label.set_color("#334155")
            slider.valtext.set_color("#111827")

        self.buttons["elastic"] = Button(
            self.fig.add_axes((0.46, 0.248, 0.11, 0.056)), "Elastic"
        )
        self.buttons["inelastic"] = Button(
            self.fig.add_axes((0.46, 0.186, 0.11, 0.056)), "Inelastic"
        )
        self.buttons["explosive"] = Button(
            self.fig.add_axes((0.46, 0.124, 0.11, 0.056)), "Explosive"
        )

        self.buttons["auto"] = Button(
            self.fig.add_axes((0.575, 0.236, 0.09, 0.062)), "Auto run 9"
        )
        self.buttons["stop_auto"] = Button(
            self.fig.add_axes((0.575, 0.162, 0.09, 0.062)), "Stop auto"
        )

        self.buttons["clear"] = Button(
            self.fig.add_axes((0.655, 0.236, 0.07, 0.062)), "Clear"
        )
        self.buttons["save"] = Button(
            self.fig.add_axes((0.655, 0.162, 0.07, 0.062)), "Save CSV"
        )

        button_style = {
            "elastic": ("#c5e4ff", "#103a62"),
            "inelastic": ("#ffe4b8", "#5a3710"),
            "explosive": ("#e9ddff", "#41206b"),
            "auto": ("#d8fae1", "#14532d"),
            "stop_auto": ("#fee2e2", "#7f1d1d"),
            "clear": ("#e5e7eb", "#111827"),
            "save": ("#dbeafe", "#1e3a8a"),
        }
        for name, (bg, fg) in button_style.items():
            self.buttons[name].ax.set_facecolor(bg)
            self.buttons[name].label.set_color(fg)
            self.buttons[name].hovercolor = "#ffffff"

        self.buttons["elastic"].on_clicked(lambda _: self.start_trial("Elastic"))
        self.buttons["inelastic"].on_clicked(lambda _: self.start_trial("Inelastic"))
        self.buttons["explosive"].on_clicked(lambda _: self.start_trial("Explosive"))
        self.buttons["auto"].on_clicked(lambda _: self.start_auto_run())
        self.buttons["stop_auto"].on_clicked(lambda _: self.stop_auto_run())
        self.buttons["clear"].on_clicked(lambda _: self.clear_trials())
        self.buttons["save"].on_clicked(lambda _: self.save_csv())

    def _on_key(self, event) -> None:
        if event.key == "1":
            self.start_trial("Elastic")
        elif event.key == "2":
            self.start_trial("Inelastic")
        elif event.key == "3":
            self.start_trial("Explosive")
        elif event.key == "a":
            self.start_auto_run()
        elif event.key == "x":
            self.stop_auto_run()
        elif event.key == "c":
            self.clear_trials()
        elif event.key == "s":
            self.save_csv()

    def _reset_history(self) -> None:
        self.time_hist = [0.0]
        self.red_x_hist = [self.red_x]
        self.blue_x_hist = [self.blue_x]
        self.red_v_hist = [self.red_v]
        self.blue_v_hist = [self.blue_v]

    def start_trial(self, mode: str, overrides: dict[str, float] | None = None) -> None:
        overrides = overrides or {}
        self.mode = mode
        self.running = True
        self.stuck = False
        self.t = 0.0

        self.event_happened = False
        self.post_event_captured = False
        self.collision_time = -1.0
        self.pending_explosion = False

        if mode in ("Elastic", "Inelastic"):
            launch_target = float(overrides.get("launch", self.sliders["launch"].val))
            gap_target = float(overrides.get("gap", self.sliders["gap"].val))
            gap = float(np.clip(gap_target + self.rng.normal(0.0, 0.008), 0.20, 1.00))
            self.red_x = 0.35
            self.blue_x = min(
                self.TRACK_LENGTH - 0.25, self.red_x + self.CART_LENGTH + gap
            )
            self.red_v = max(0.08, launch_target + self.rng.normal(0.0, 0.015))
            self.blue_v = self.rng.normal(0.0, 0.003)
        else:
            self.red_x = 0.96
            self.blue_x = self.red_x + self.CART_LENGTH
            self.red_v = 0.0
            self.blue_v = 0.0

            spring_target = float(overrides.get("spring_e", self.SPRING_E_MEAN))
            spring_e = max(0.0, spring_target + self.rng.normal(0.0, self.SPRING_E_STD))
            self.explosion_red_speed = np.sqrt(
                2.0
                * spring_e
                * self.mass_blue
                / (self.mass_red * (self.mass_red + self.mass_blue))
            )
            self.explosion_blue_speed = np.sqrt(
                2.0
                * spring_e
                * self.mass_red
                / (self.mass_blue * (self.mass_red + self.mass_blue))
            )
            self.pending_explosion = True

        self.red_y = 0.17
        self.blue_y = 0.17
        self._reset_history()

        v_red_i = self.red_v if mode != "Explosive" else 0.0
        v_blue_i = self.blue_v if mode != "Explosive" else 0.0
        self.p_initial = self.mass_red * self._measured_velocity(
            v_red_i
        ) + self.mass_blue * self._measured_velocity(v_blue_i)

        self.v_red_measured_final = 0.0
        self.v_blue_measured_final = 0.0
        self.table_dirty = True
        self.status_text.set_text(f"Running {mode} trial")

    def _build_lab_auto_plan(self) -> list[dict[str, float | str]]:
        return [
            {"mode": "Elastic", "launch": 0.60, "gap": 0.30, "mu": 0.012},
            {"mode": "Elastic", "launch": 0.78, "gap": 0.52, "mu": 0.014},
            {"mode": "Elastic", "launch": 0.96, "gap": 0.74, "mu": 0.016},
            {"mode": "Inelastic", "launch": 0.58, "gap": 0.30, "mu": 0.012},
            {"mode": "Inelastic", "launch": 0.74, "gap": 0.52, "mu": 0.014},
            {"mode": "Inelastic", "launch": 0.90, "gap": 0.74, "mu": 0.016},
            {"mode": "Explosive", "spring_e": 0.072, "mu": 0.012},
            {"mode": "Explosive", "spring_e": 0.080, "mu": 0.014},
            {"mode": "Explosive", "spring_e": 0.088, "mu": 0.016},
        ]

    def start_auto_run(self) -> None:
        self.clear_trials()
        self.auto_queue = self._build_lab_auto_plan()
        self.auto_active = True
        self.auto_wait_frames = 1
        self.running = False
        self.table_dirty = True
        self.status_text.set_text("Auto run queued: 9 lab-style trials")

    def stop_auto_run(self) -> None:
        self.auto_active = False
        self.auto_queue = []
        self.auto_wait_frames = 0
        self.table_dirty = True
        self.status_text.set_text("Auto run stopped")

    def _measured_velocity(self, true_v: float) -> float:
        return true_v + self.rng.normal(0.0, self.SENSOR_NOISE_STD)

    def _friction_step(self, v: float) -> float:
        mu = self.sliders["mu"].val
        if abs(v) < 1e-8 or mu <= 0.0:
            return v
        dv = mu * self.G * self.dt
        if abs(v) <= dv:
            return 0.0
        return v - np.sign(v) * dv

    def _release_explosion_if_ready(self) -> None:
        if self.mode != "Explosive" or not self.pending_explosion:
            return
        if self.t < self.EXPLOSION_RELEASE_DELAY:
            return

        self.red_v = -self.explosion_red_speed
        self.blue_v = self.explosion_blue_speed
        self.pending_explosion = False
        self.event_happened = True
        self.collision_time = self.t

    def _handle_boundaries(self) -> None:
        half_len = self.CART_LENGTH / 2

        if self.red_x - half_len < 0.0:
            self.red_x = half_len
            self.red_v = -self.WALL_DAMPING * self.red_v
        elif self.red_x + half_len > self.TRACK_LENGTH:
            self.red_x = self.TRACK_LENGTH - half_len
            self.red_v = -self.WALL_DAMPING * self.red_v

        if self.blue_x - half_len < 0.0:
            self.blue_x = half_len
            self.blue_v = -self.WALL_DAMPING * self.blue_v
        elif self.blue_x + half_len > self.TRACK_LENGTH:
            self.blue_x = self.TRACK_LENGTH - half_len
            self.blue_v = -self.WALL_DAMPING * self.blue_v

    def _handle_collision(self) -> None:
        if self.mode not in ("Elastic", "Inelastic"):
            return

        gap = self.blue_x - self.red_x - self.CART_LENGTH
        if gap > 0.0 or self.red_v <= self.blue_v:
            return

        overlap = -gap
        self.red_x -= overlap / 2.0
        self.blue_x += overlap / 2.0

        if self.mode == "Inelastic":
            shared = (self.mass_red * self.red_v + self.mass_blue * self.blue_v) / (
                self.mass_red + self.mass_blue
            )
            self.red_v = shared
            self.blue_v = shared
            self.stuck = True
        else:
            e = float(
                np.clip(
                    self.ELASTIC_E_MEAN + self.rng.normal(0.0, self.ELASTIC_E_STD),
                    0.0,
                    1.0,
                )
            )
            m1, m2 = self.mass_red, self.mass_blue
            u1, u2 = self.red_v, self.blue_v
            self.red_v = ((m1 - e * m2) * u1 + (1 + e) * m2 * u2) / (m1 + m2)
            self.blue_v = ((1 + e) * m1 * u1 + (m2 - e * m1) * u2) / (m1 + m2)

        if not self.event_happened:
            self.event_happened = True
            self.collision_time = self.t

    def _capture_post_event(self) -> None:
        if not self.event_happened or self.post_event_captured:
            return

        wait = 0.08 if self.mode in ("Elastic", "Inelastic") else 0.10
        if self.t < self.collision_time + wait:
            return

        self.v_red_measured_final = self._measured_velocity(self.red_v)
        self.v_blue_measured_final = self._measured_velocity(self.blue_v)
        self.post_event_captured = True

    def _finish_trial(self) -> None:
        if not self.mode:
            return

        p_final = (
            self.mass_red * self.v_red_measured_final
            + self.mass_blue * self.v_blue_measured_final
        )
        if abs(self.p_initial) < 1e-8:
            pct_err = np.nan
        else:
            pct_err = abs((p_final - self.p_initial) / self.p_initial) * 100.0

        trial_no = len(self.results[self.mode]) + 1
        self.results[self.mode].append(
            TrialResult(
                mode=self.mode,
                trial=trial_no,
                mass_red=self.mass_red,
                mass_blue=self.mass_blue,
                v_red_final=self.v_red_measured_final,
                v_blue_final=self.v_blue_measured_final,
                p_initial=self.p_initial,
                p_final=p_final,
                percent_error=pct_err,
            )
        )

        self.running = False
        self.status_text.set_text(f"{self.mode} trial {trial_no} complete")
        self.table_dirty = True

        if self.auto_active:
            self.auto_wait_frames = 16

    def _step_physics(self) -> None:
        if not self.running:
            return

        self._release_explosion_if_ready()

        self.red_v = self._friction_step(self.red_v)
        self.blue_v = self._friction_step(self.blue_v)

        self.red_x += self.red_v * self.dt
        self.blue_x += self.blue_v * self.dt

        if self.stuck:
            shared = (self.mass_red * self.red_v + self.mass_blue * self.blue_v) / (
                self.mass_red + self.mass_blue
            )
            self.red_v = shared
            self.blue_v = shared
            self.blue_x = self.red_x + self.CART_LENGTH

        self._handle_collision()
        self._handle_boundaries()

        self.t += self.dt
        self.time_hist.append(self.t)
        self.red_x_hist.append(self.red_x)
        self.blue_x_hist.append(self.blue_x)
        self.red_v_hist.append(self.red_v)
        self.blue_v_hist.append(self.blue_v)

        self._capture_post_event()

        quiet_enough = (
            self.event_happened
            and self.t > 1.2
            and abs(self.red_v) < 0.01
            and abs(self.blue_v) < 0.01
        )
        if self.t >= 6.0 or quiet_enough:
            if not self.post_event_captured:
                self.v_red_measured_final = self._measured_velocity(self.red_v)
                self.v_blue_measured_final = self._measured_velocity(self.blue_v)
            self._finish_trial()

    def _update_drawables(self) -> None:
        self.red_patch.set_x(self.red_x - self.CART_LENGTH / 2)
        self.blue_patch.set_x(self.blue_x - self.CART_LENGTH / 2)
        self.red_patch.set_y(self.red_y - self.CART_WIDTH / 2)
        self.blue_patch.set_y(self.blue_y - self.CART_WIDTH / 2)

        self.live_text.set_text(
            f"mass each = {self.MASS_KG:.3f} kg   "
            f"vR={self.red_v:+.3f} m/s   vB={self.blue_v:+.3f} m/s"
        )

        self.red_pos_line.set_data(self.time_hist, self.red_x_hist)
        self.blue_pos_line.set_data(self.time_hist, self.blue_x_hist)
        self.red_vel_line.set_data(self.time_hist, self.red_v_hist)
        self.blue_vel_line.set_data(self.time_hist, self.blue_v_hist)

        max_t = max(6.0, self.t + 0.2)
        self.ax_pos.set_xlim(0, max_t)
        self.ax_vel.set_xlim(0, max_t)

    def _table_rows(self) -> list[list[str]]:
        rows: list[list[str]] = []
        for mode in ("Elastic", "Inelastic", "Explosive"):
            mode_rows = self.results[mode][-6:]
            if not mode_rows:
                rows.append([mode, "-", "-", "-", "-", "-", "-", "-", "-"])
                continue

            for result in mode_rows:
                err_text = (
                    "N/A"
                    if np.isnan(result.percent_error)
                    else f"{result.percent_error:0.2f}"
                )
                rows.append(
                    [
                        result.mode,
                        f"{result.trial}",
                        f"{result.mass_red:0.2f}",
                        f"{result.mass_blue:0.2f}",
                        f"{result.v_red_final:+0.3f}",
                        f"{result.v_blue_final:+0.3f}",
                        f"{result.p_initial:+0.3f}",
                        f"{result.p_final:+0.3f}",
                        err_text,
                    ]
                )

        if len(rows) > self.TABLE_VISIBLE_ROWS:
            rows = rows[-self.TABLE_VISIBLE_ROWS :]

        empty_row = ["" for _ in range(9)]
        while len(rows) < self.TABLE_VISIBLE_ROWS:
            rows.append(empty_row.copy())
        return rows

    def _refresh_table(self) -> None:
        rows = self._table_rows()
        for row_idx, row in enumerate(rows, start=1):
            mode = row[0]
            zebra = "#ffffff" if row_idx % 2 else "#f8fbff"
            for col_idx, value in enumerate(row):
                cell = self.results_table[(row_idx, col_idx)]
                cell.get_text().set_text(value)
                cell.set_edgecolor("#d8dfeb")
                cell.set_linewidth(0.7)

                if mode:
                    if col_idx == 0:
                        cell.set_facecolor(self.MODE_COLORS.get(mode, "#ecf2fa"))
                        cell.get_text().set_fontweight("bold")
                        cell.get_text().set_color("#1f2937")
                    else:
                        cell.set_facecolor(zebra)
                        cell.get_text().set_fontweight("normal")
                        cell.get_text().set_color("#1f2937")
                else:
                    cell.set_facecolor("#fbfcfe")
                    cell.get_text().set_fontweight("normal")
                    cell.get_text().set_color("#9aa3b2")

        keys = "Keys: 1/2/3 modes, A auto, X stop, C clear, S save"
        auto_text = f" | auto queue: {len(self.auto_queue)}" if self.auto_active else ""
        self.table_meta_text.set_text(
            "Mass: 0.720 kg each | noise: 0.006 m/s | e: 0.92 | springE: 0.08 J"
            f"\n{keys}{auto_text}"
        )

    def clear_trials(self) -> None:
        self.results = {"Elastic": [], "Inelastic": [], "Explosive": []}
        self.table_dirty = True
        self.status_text.set_text("Cleared all trials")

    def save_csv(self, path: str = "lab1_results.csv") -> None:
        out = Path(path)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "mode",
                    "trial",
                    "mass_red_kg",
                    "mass_blue_kg",
                    "v_red_final_m_s",
                    "v_blue_final_m_s",
                    "p_initial_kg_m_s",
                    "p_final_kg_m_s",
                    "percent_error",
                ]
            )
            for mode in ("Elastic", "Inelastic", "Explosive"):
                for r in self.results[mode]:
                    writer.writerow(
                        [
                            r.mode,
                            r.trial,
                            f"{r.mass_red:.6f}",
                            f"{r.mass_blue:.6f}",
                            f"{r.v_red_final:.6f}",
                            f"{r.v_blue_final:.6f}",
                            f"{r.p_initial:.6f}",
                            f"{r.p_final:.6f}",
                            ""
                            if np.isnan(r.percent_error)
                            else f"{r.percent_error:.6f}",
                        ]
                    )
        self.status_text.set_text(f"Saved results to {out}")

    def _animate(self, _frame: int):
        if self.auto_active and not self.running:
            if self.auto_wait_frames > 0:
                self.auto_wait_frames -= 1
            elif self.auto_queue:
                next_trial = self.auto_queue.pop(0)
                self.table_dirty = True
                mode = str(next_trial["mode"])
                if "mu" in next_trial:
                    self.sliders["mu"].set_val(float(next_trial["mu"]))
                if "launch" in next_trial:
                    self.sliders["launch"].set_val(float(next_trial["launch"]))
                if "gap" in next_trial:
                    self.sliders["gap"].set_val(float(next_trial["gap"]))

                overrides = {
                    key: float(value)
                    for key, value in next_trial.items()
                    if key in ("launch", "gap", "spring_e")
                }
                self.start_trial(mode, overrides)
            else:
                self.auto_active = False
                self.table_dirty = True
                self.status_text.set_text("Auto run complete: 9 trials done")

        if self.running:
            for _ in range(4):
                if not self.running:
                    break
                self._step_physics()

        self._update_drawables()
        if self.table_dirty:
            self._refresh_table()
            self.table_dirty = False

        return (
            self.red_patch,
            self.blue_patch,
            self.red_pos_line,
            self.blue_pos_line,
            self.red_vel_line,
            self.blue_vel_line,
        )

    def run(self) -> None:
        self.animation = FuncAnimation(self.fig, self._animate, interval=20, blit=False)
        self.start_auto_run()
        plt.show()


def main() -> None:
    print("LAB 10M1 simulator: starting auto 3x3 trials.")
    CollisionLab().run()


if __name__ == "__main__":
    main()
