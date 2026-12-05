"""
control/movable_nose.py
=======================
Ruchomy nos (control_type: movable_nose): ostroluk wychylany wzgledem kadluba
na przegubie dwuosiowym na podstawie nosa (wychylenia d_pitch, d_yaw).

ZRODLO WSPOLCZYNNIKOW
---------------------
DATCOM 97 nie opisuje nosa wygietego wzgledem kadluba — $AXIBOD i $ELLBOD
maja przekroje zawsze wycentrowane na osi, nie ma linii szkieletowej kadluba.
Dlatego nos liczymy jako osobna bryle (sam ostroluk do przegubu) w sweepie
kata natarcia (run_control_datcom.py nose):
    CN(alfa), CA(alfa), CM(alfa) wzgledem PRZEGUBU, alfa >= 0, kazdy Mach.

MODEL
-----
Nos wychylony o (d_pitch, d_yaw) ma os obrocona wzgledem kadluba:
    R_BN = Rz(d_yaw) * Ry(d_pitch)     (uklad nosa N -> uklad ciala B)
  +d_pitch (obrot wokol +Y): czubek w gore (-Z),
  +d_yaw   (obrot wokol +Z): czubek w prawo (+Y).
Predkosc w ukladzie nosa v_N = R_BN^T v_B daje lokalny calkowity kat natarcia
alfa_t i kierunek przeplywu poprzecznego c = (0, cy, cz). Nos osiowosymetryczny:
    F_N = q S (-CA, -CN*cy, -CN*cz)          (sila normalna przeciw przeplywowi)
    M_N = q S d CM (0, cz, -cy)              (wzgledem przegubu)
Do ukladu ciala: F_B = R_BN F_N, M_B = R_BN M_N + r x F_B, r = (xcg - x_przegubu, 0, 0).
Do modelu trafia PRZYROST: obciazenie(delta) - obciazenie(0), bo nos
niewychylony jest juz w pasywnej aerodynamice calej rakiety.

POMIJA: zmiane oplywu reszty kadluba za wygietym nosem i wplyw wirow nosa na
ogon (wg teorii smuklego ciala cylinder nie wnosi sily nosnej, wiec przy malych
katach to efekty drugiego rzedu); przesuniecie srodka masy przy wychyleniu.

KONWENCJA (jak canardy, control/effectors/aero_surface.py):
  +d_pitch -> nos w gore (+My), sila do gory (Fz < 0),
  +d_yaw   -> nos w prawo (+Mz), sila w prawo (Fy > 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .effectors.base import Effector
from .types import ControlWrench, FlightState

NOSE_KEYS = ("CN", "CA", "CM")
NOSE_CHANNELS = ("d_pitch", "d_yaw")


@dataclass
class NoseAeroTable:
    """Obciazenie samego nosa: CN, CA, CM (wzgledem przegubu) od (alfa >= 0, Mach)."""
    alpha_deg: np.ndarray                   # (n_alpha,) >= 0
    mach:      np.ndarray                   # (n_mach,)
    coeffs:    Dict[str, np.ndarray]        # key -> (n_alpha, n_mach)
    hinge_x:   float = 0.0                  # [m od nosa] = XCG decka
    S_ref:     float = 0.0
    d_ref:     float = 0.0
    source:    str = ""
    _ip: Optional[dict] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        self._build()

    def _build(self):
        g = (np.asarray(self.alpha_deg, float), np.asarray(self.mach, float))
        self._ip = {k: RegularGridInterpolator(g, np.asarray(self.coeffs[k], float),
                                               method="linear", bounds_error=False,
                                               fill_value=None) for k in NOSE_KEYS}

    def __getstate__(self):
        s = self.__dict__.copy(); s["_ip"] = None; return s

    def __setstate__(self, st):
        self.__dict__.update(st); self._build()

    def interp(self, alpha_deg: float, mach: float) -> Dict[str, float]:
        a = float(np.clip(alpha_deg, self.alpha_deg[0], self.alpha_deg[-1]))
        m = float(np.clip(mach, self.mach[0], self.mach[-1]))
        pt = np.array([[a, m]])
        return {k: float(ip(pt)[0]) for k, ip in self._ip.items()}


def build_nose_table(run_dir, verbose: bool = True) -> NoseAeroTable:
    """NoseAeroTable z wyniku `run_control_datcom.py nose` (datcom_nose.out)."""
    from datcom_io.missile_datcom_reader import parse_missile_datcom_cases
    out = Path(run_dir) / "datcom_nose.out"
    g = parse_missile_datcom_cases(out)[0]
    mach = np.asarray(sorted(c.mach for c in g.cases), float)
    alpha = np.asarray(g.cases[0].alpha, float)
    if alpha.min() < -1e-9:
        raise ValueError(f"{out}: oczekiwano alfa >= 0 (nos osiowosymetryczny)")
    coeffs = {}
    for k in NOSE_KEYS:
        coeffs[k] = np.stack([np.interp(alpha, np.asarray(g.get_case(M).alpha, float),
                                        np.asarray(getattr(g.get_case(M), k), float))
                              for M in mach], axis=1)
    c0 = g.cases[0]
    tab = NoseAeroTable(alpha_deg=alpha, mach=mach, coeffs=coeffs, hinge_x=float(c0.xcg),
                        S_ref=float(c0.sref), d_ref=float(c0.lref), source=str(out))
    if verbose:
        i = int(np.argmin(np.abs(alpha - 4.0)))
        j = int(np.argmin(np.abs(mach - 0.8)))
        print(f"[nose] {out.name}: alfa {alpha.min():.0f}..{alpha.max():.0f} deg, Mach "
              f"{mach.min()}..{mach.max()}; CN(4 deg, M{mach[j]}) = {coeffs['CN'][i, j]:.4f}")
    return tab


def slender_body_nose_table(length: float, diameter: float, hinge_x: Optional[float] = None,
                            alpha_deg=None, mach=None, x_cp_frac: float = 0.466,
                            ca: float = 0.1) -> NoseAeroTable:
    """
    Tablica analityczna (teoria smuklego ciala) do testow bez DATCOM:
    CN = sin(2 alfa) (podstawa nosa = pole odniesienia), srodek nacisku
    x_cp_frac * dlugosci od czubka (ostroluk ~0.466), CM wzgledem przegubu
    = CN * (hinge_x - x_cp) / d (dodatnie: sila do gory przed przegubem).
    """
    a = np.asarray(alpha_deg if alpha_deg is not None else np.arange(0.0, 26.0, 2.0), float)
    m = np.asarray(mach if mach is not None else [0.1, 0.8, 2.0], float)
    hx = float(hinge_x if hinge_x is not None else length)
    cn = np.sin(2.0 * np.radians(a))[:, None] * np.ones((1, len(m)))
    cm = cn * (hx - x_cp_frac * length) / diameter
    return NoseAeroTable(alpha_deg=a, mach=m,
                         coeffs={"CN": cn, "CA": ca * np.ones_like(cn), "CM": cm},
                         hinge_x=hx, S_ref=np.pi * diameter ** 2 / 4, d_ref=diameter,
                         source="slender-body")


# ---------------------------------------------------------------------------
def nose_rotation(d_pitch: float, d_yaw: float) -> np.ndarray:
    """R_BN = Rz(d_yaw) Ry(d_pitch) [rad]: wektor w ukladzie nosa -> uklad ciala."""
    cy, sy = np.cos(d_yaw), np.sin(d_yaw)
    cp, sp = np.cos(d_pitch), np.sin(d_pitch)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return Rz @ Ry


class MovableNoseEffector(Effector):
    """Przyrost sil i momentow od wychylenia nosa (patrz docstring modulu)."""

    channels = NOSE_CHANNELS

    def __init__(self, table: NoseAeroTable, S_ref: float, d_ref: float,
                 hinge_x: Optional[float] = None, max_deflection_deg: float = 10.0,
                 xcg_default: float = 0.0, name: str = "movable_nose"):
        if table.d_ref > 0 and abs(d_ref - table.d_ref) > 0.05 * d_ref:
            raise ValueError(f"MovableNoseEffector: tablica w LREF={table.d_ref} m, "
                             f"model mnozy przez d_ref={d_ref} m — przelicz DATCOM")
        self.table, self.S_ref, self.d_ref = table, float(S_ref), float(d_ref)
        self.hinge_x = float(hinge_x if hinge_x is not None else table.hinge_x)
        self.max_defl = float(max_deflection_deg)
        self.xcg_default = float(xcg_default)
        self.name = name

    @classmethod
    def from_geometry(cls, table, geom, **kw):
        return cls(table, geom.S_ref, geom.d_ref, **kw)

    def deflections(self, u: np.ndarray) -> Tuple[float, float]:
        """(d_pitch, d_yaw) [deg] przyciete do stozka max_deflection_deg."""
        u = np.asarray(u, float)
        dp = float(u[0]) if u.size > 0 else 0.0
        dy = float(u[1]) if u.size > 1 else 0.0
        mag = np.hypot(dp, dy)
        if mag > self.max_defl > 0.0:
            dp, dy = dp * self.max_defl / mag, dy * self.max_defl / mag
        return dp, dy

    def nose_load(self, fs: FlightState, d_pitch_deg: float, d_yaw_deg: float):
        """(F_B, M_B wzgledem srodka masy, alfa_t nosa [deg]) przy danym wychyleniu."""
        V = fs.speed if fs.speed > 1e-6 else 1.0
        vB = np.array([V * np.cos(fs.beta) * np.cos(fs.alpha), V * np.sin(fs.beta),
                       V * np.cos(fs.beta) * np.sin(fs.alpha)])
        R = nose_rotation(np.radians(d_pitch_deg), np.radians(d_yaw_deg))
        vN = R.T @ vB
        vt = float(np.hypot(vN[1], vN[2]))
        alpha_t = float(np.degrees(np.arctan2(vt, vN[0])))
        cy, cz = (vN[1] / vt, vN[2] / vt) if vt > 1e-9 else (0.0, 0.0)
        c = self.table.interp(alpha_t, fs.mach)
        qS = fs.q_dyn * self.S_ref
        F_N = np.array([-c["CA"] * qS, -c["CN"] * qS * cy, -c["CN"] * qS * cz])
        M_N = c["CM"] * qS * self.d_ref * np.array([0.0, cz, -cy])
        F_B = R @ F_N
        xcg = fs.xcg if fs.xcg > 0.0 else self.xcg_default
        r = np.array([xcg - self.hinge_x, 0.0, 0.0])     # od srodka masy do przegubu
        M_B = R @ M_N + np.cross(r, F_B)
        return F_B, M_B, alpha_t

    def wrench(self, u: np.ndarray, fs: FlightState) -> ControlWrench:
        dp, dy = self.deflections(u)
        diag = {"d_pitch_act": dp, "d_yaw_act": dy}
        if fs.q_dyn <= 0.0:
            return ControlWrench(diag=diag)
        F1, M1, a1 = self.nose_load(fs, dp, dy)
        F0, M0, _ = self.nose_load(fs, 0.0, 0.0)
        F, M = F1 - F0, M1 - M0
        diag.update({"nose_alpha_t_deg": a1, "M_ctrl": float(M[1]),
                     "M_ctrl_yaw": float(M[2]), "M_ctrl_roll": float(M[0])})
        if a1 > self.table.alpha_deg[-1]:
            diag["nose_alpha_clipped"] = 1.0
        return ControlWrench(F=F, M=M, diag=diag)


def build_movable_nose_control(cfg, geom, commander, table: Optional[NoseAeroTable] = None,
                               run_dir=None):
    """ControlSystem dla control_type: movable_nose (aktuator z sekcji actuator)."""
    from .system import ControlSystem, build_actuator_from_config
    if getattr(cfg, "control_type", None) != "movable_nose" or cfg.movable_nose is None:
        raise ValueError("build_movable_nose_control: wymaga control_type: movable_nose")
    mn = cfg.movable_nose
    if table is None:
        if run_dir is None:
            run_dir = Path(__file__).resolve().parent.parent / "datcom_runs" / cfg.name
        table = build_nose_table(run_dir, verbose=False)
    eff = MovableNoseEffector.from_geometry(table, geom, hinge_x=mn.hinge_x,
                                            max_deflection_deg=mn.max_deflection_deg,
                                            xcg_default=cfg.mass.xcg_ref)
    act = build_actuator_from_config(getattr(cfg, "actuator", None), n_channels=2)
    return ControlSystem(commander, act, [eff])
