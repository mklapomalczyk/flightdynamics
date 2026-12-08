"""
control/aerobrakes.py
=====================
Hamulce aerodynamiczne (control_type: aerobrakes): n paneli na obwodzie
kadluba, kazdy wysuwany niezaleznie o kat 0..max (0 = schowany).

Zasada dzialania: panele daja glownie OPOR, a niewielka sile nosna.
  * wysuniecie symetryczne — hamowanie (CA), a przy kacie natarcia opor
    dzialajacy wzdluz predkosci ma skladowa normalna za srodkiem masy
    (efekt "lotki": wzrost statecznosci),
  * wysuniecie NIESYMETRYCZNE — moment pochylajacy/odchylajacy: opor panelu
    na ramieniu promieniowym (D * r) plus promieniowa skladowa sily plyty
    na ramieniu osiowym (xcg - x_panelu).

SZKIELET (niezalezny od metody wyznaczenia wspolczynnikow)
----------------------------------------------------------
  komenda (mixed: d_pitch, d_yaw, brake | per_panel: brake_1..n)
  -> aktuator -> mikser na panele -> tablica JEDNEGO panelu (panel na gorze,
  osie mach, alpha, beta, brake w ukladzie panelu) obrocona do kazdego panelu
  -> suma sil i momentow -> model 6DOF
  (control/increment_table.py: IncrementTable, PanelIncrementEffector).
Plik tablicy: aerobrakes.aero_table, domyslnie
datcom_runs/<konfiguracja>/aerobrake_panel.npz.

METODA UPROSZCZONA (etap przesiewowy, fidelity = screening_low)
----------------------------------------------------------------
screening_aerobrake_table(cfg, k_cross, fin_shading, radial_factor):
  * opor panelu (pole czolowe): D = eta * q * Cd * A * sin(delta), wzdluz
    predkosci lokalnej, przylozony w srodku panelu (x_panelu,
    r = R + L/2 sin(delta)),
  * sila promieniowa plyty: radial_factor * eta * q * Cd * A * sin(delta)
    * cos(delta); zawias "front" (tylna krawedz na zewnatrz) -> do osi,
    "rear" -> od osi,
  * eta = max(0, 1 + k_cross * (e_r . v)) — panel po stronie nawietrznej
    mocniej obciazony, po zawietrznej slabiej (cien kadluba),
  * zacienienie statecznikow: stateczniki za wysunietym panelem traca
    fin_shading * sin(delta) * g swojej sily normalnej (g = 1 w linii
    panelu, 0 gdy panel jest posrodku miedzy statecznikami); sila
    statecznika z teorii plata o malym wydluzeniu.
Parametry k_cross, fin_shading, radial_factor sa parametrami NIEPEWNOSCI
(AEROBRAKE_PARAM_RANGES) — etap przesiewowy liczy pasmo wynikow, CFD je
wyznaczy. Pomija interferencje miedzy panelami i oderwanie przed panelem
(nadcisnienie na kadlubie).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .increment_table import (IncrementTable, PanelIncrementEffector, body_velocity_dir,
                              resolve_table_path)

AEROBRAKE_PARAM_RANGES = {"k_cross": (0.0, 3.0), "fin_shading": (0.0, 0.8),
                          "radial_factor": (0.0, 1.0)}
AEROBRAKE_PARAM_NOMINAL = {"k_cross": 1.5, "fin_shading": 0.4, "radial_factor": 0.5}
MIXED_CHANNELS = ("d_pitch", "d_yaw", "brake")


def panel_angles_deg(ab) -> np.ndarray:
    """PHI paneli [deg] (od gory, zgodnie z ruchem wskazowek zegara patrzac od tylu)."""
    return (ab.roll_offset_deg + 360.0 * np.arange(ab.n_panels) / ab.n_panels) % 360.0


def brake_channels(ab):
    if ab.command_mode == "mixed":
        return MIXED_CHANNELS
    return tuple(f"brake_{i + 1}" for i in range(ab.n_panels))


def brake_mixer(ab) -> np.ndarray:
    """(n_paneli x n_kanalow). mixed: delta_i = d_pitch cos PHI + d_yaw sin PHI + brake."""
    if ab.command_mode == "mixed":
        phi = np.radians(panel_angles_deg(ab))
        return np.column_stack([np.cos(phi), np.sin(phi), np.ones_like(phi)])
    return np.eye(ab.n_panels)


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


class AerobrakePanelModel:
    """Obciazenie JEDNEGO panelu (na gorze, PHI = 0) przy q = 1 Pa, uklad panelu."""

    def __init__(self, cfg, k_cross: float, fin_shading: float, radial_factor: float):
        ab = cfg.aerobrakes
        self.R = cfg.body.diameter / 2.0
        self.A, self.L, self.cd = ab.panel_area, ab.panel_length, ab.cd_plate
        self.x_p = ab.position_x
        self.hinge_sign = -1.0 if ab.hinge == "front" else 1.0
        self.k_cross, self.fin_shading, self.radial_factor = k_cross, fin_shading, radial_factor
        self.fins = []
        aft = [f for f in cfg.fins if f.position > ab.position_x]
        if fin_shading > 0.0 and aft:
            f = aft[0]
            if f.count % ab.n_panels != 0:
                raise ValueError(f"aerobrakes: zacienienie statecznikow wymaga, by liczba "
                                 f"statecznikow ({f.count}) byla wielokrotnoscia liczby paneli "
                                 f"({ab.n_panels}) — jedna tablica panelu musi pasowac do kazdego")
            lam = f.tip_chord / f.root_chord
            S_f = 0.5 * (f.root_chord + f.tip_chord) * f.span
            mac = 2.0 / 3.0 * f.root_chord * (1 + lam + lam ** 2) / (1 + lam)
            y_mac = f.span / 3.0 * (1 + 2 * lam) / (1 + lam)
            x_ac = f.position + y_mac * np.tan(np.radians(f.sweep_le)) + 0.25 * mac
            AR = (2 * f.span) ** 2 / (2 * S_f)                       # para paneli
            cna = 2 * np.pi * AR / (2 + np.sqrt(4 + AR ** 2))        # [1/rad], na pole S_f
            for j in range(f.count):
                phi = _wrap180(f.roll_offset + 360.0 * j / f.count - ab.roll_offset_deg)
                lim = 180.0 / f.count
                g = np.cos(np.radians(f.count * phi / 2.0)) if abs(phi) < lim else 0.0
                if g > 1e-12:
                    self.fins.append(dict(phi=np.radians(phi), g=g, S=S_f, cna=cna, x=x_ac,
                                          r=self.R + y_mac))

    def load(self, alpha_deg: float, beta_deg: float, delta_deg: float, x_ref: float):
        v = body_velocity_dir(np.radians(alpha_deg), np.radians(beta_deg))
        e_r = np.array([0.0, 0.0, -1.0])
        sd, cd_ = np.sin(np.radians(delta_deg)), np.cos(np.radians(delta_deg))
        eta = max(0.0, 1.0 + self.k_cross * float(e_r @ v))
        D = eta * self.cd * self.A * sd
        F_p = -D * v + self.hinge_sign * self.radial_factor * eta * self.cd * self.A * sd * cd_ * e_r
        P_p = np.array([x_ref - self.x_p, 0.0, 0.0]) + (self.R + 0.5 * self.L * sd) * e_r
        F, M = F_p.copy(), np.cross(P_p, F_p)
        for fn in self.fins:
            e_t = np.array([0.0, np.cos(fn["phi"]), np.sin(fn["phi"])])
            e_rf = np.array([0.0, np.sin(fn["phi"]), -np.cos(fn["phi"])])
            F_fin = -fn["S"] * fn["cna"] * float(v @ e_t) * e_t
            dF = -self.fin_shading * sd * fn["g"] * F_fin
            P_f = np.array([x_ref - fn["x"], 0.0, 0.0]) + fn["r"] * e_rf
            F, M = F + dF, M + np.cross(P_f, dF)
        return F, M


def screening_aerobrake_table(cfg, k_cross: float = AEROBRAKE_PARAM_NOMINAL["k_cross"],
                              fin_shading: float = AEROBRAKE_PARAM_NOMINAL["fin_shading"],
                              radial_factor: float = AEROBRAKE_PARAM_NOMINAL["radial_factor"],
                              angle_step_deg: float = 2.0, max_angle_deg: float = 12.0,
                              brake_step_deg: float = 10.0) -> IncrementTable:
    """Tablica panelu z metody uproszczonej (fidelity = screening_low)."""
    ab = cfg.aerobrakes
    d = cfg.body.diameter
    S = np.pi * d ** 2 / 4
    model = AerobrakePanelModel(cfg, k_cross, fin_shading, radial_factor)
    ang = np.arange(-max_angle_deg, max_angle_deg + 1e-9, angle_step_deg)
    brake = np.arange(0.0, ab.max_deployment_deg + 1e-9, brake_step_deg)
    if brake[-1] < ab.max_deployment_deg - 1e-9:
        brake = np.append(brake, ab.max_deployment_deg)
    machs = cfg.flight_conditions.mach
    mach = np.array([min(machs), max(machs)], float)
    x_ref = cfg.mass.xcg_ref
    shape = (len(mach), len(ang), len(ang), len(brake))
    out = {k: np.zeros(shape) for k in ("CN", "CY", "CA", "CM", "CLN", "CLL")}
    for j, a in enumerate(ang):
        for k, b in enumerate(ang):
            for l, dl in enumerate(brake):
                F, M = model.load(a, b, dl, x_ref)
                vals = {"CA": -F[0] / S, "CY": F[1] / S, "CN": -F[2] / S,
                        "CLL": M[0] / (S * d), "CM": M[1] / (S * d), "CLN": M[2] / (S * d)}
                for key, v in vals.items():
                    out[key][:, j, k, l] = v
    return IncrementTable(
        axes={"mach": mach, "alpha": ang, "beta": ang, "brake": brake}, coeffs=out,
        S_ref=S, d_ref=d, x_ref=x_ref, fidelity="screening_low",
        params={"k_cross": k_cross, "fin_shading": fin_shading, "radial_factor": radial_factor},
        source=(f"UPROSZCZONA: plyta Cd={ab.cd_plate:g}, k_cross={k_cross:g}, "
                f"fin_shading={fin_shading:g}, radial_factor={radial_factor:g}"))


def aerobrake_effector(table: IncrementTable, geom, cfg) -> PanelIncrementEffector:
    """Efektor hamulcow: tablica panelu obracana do kazdego panelu, mikser z command_mode."""
    ab = cfg.aerobrakes
    mx = ab.max_deployment_deg
    ch = brake_channels(ab)
    lim = {"brake": (0.0, mx)} if ab.command_mode == "mixed" else {c: (0.0, mx) for c in ch}
    return PanelIncrementEffector(
        table, geom.S_ref, geom.d_ref, panel_angles_deg=panel_angles_deg(ab), channels=ch,
        mixer=brake_mixer(ab), panel_limits=(0.0, mx), panel_axis="brake",
        channel_limits=lim, xcg_default=cfg.mass.xcg_ref, name="aerobrakes")


def build_aerobrakes_control(cfg, geom, commander, table: Optional[IncrementTable] = None):
    """
    ControlSystem dla control_type: aerobrakes: commander (kanaly z
    command_mode) -> aktuator z sekcji actuator -> efektor paneli.
    table None: plik z aerobrakes.aero_table (domyslnie
    datcom_runs/<konfiguracja>/aerobrake_panel.npz).
    """
    from .system import ControlSystem, build_actuator_from_config
    if getattr(cfg, "control_type", None) != "aerobrakes" or cfg.aerobrakes is None:
        raise ValueError("build_aerobrakes_control: wymaga control_type: aerobrakes")
    if table is None:
        path = resolve_table_path(cfg, cfg.aerobrakes.aero_table, "aerobrake_panel.npz")
        if not path.exists():
            raise FileNotFoundError(
                f"Brak tablicy panelu hamulca: {path}\n"
                f"Wypelnij IncrementTable panelu wybrana metoda i zapisz (table.save(path)); "
                f"etap przesiewowy: screening_aerobrake_table(cfg, ...).save(path).")
        table = IncrementTable.load(path)
    n_ch = len(brake_channels(cfg.aerobrakes))
    act = build_actuator_from_config(getattr(cfg, "actuator", None), n_channels=n_ch)
    return ControlSystem(commander, act, [aerobrake_effector(table, geom, cfg)])
