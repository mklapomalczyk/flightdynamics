"""
control/effectors/rotating_section.py
=====================================
Efektor zamontowany na sekcji PRZEDNIEJ rakiety dual-spin — np. canardy na
glowicy, ktora obraca sie (albo jest "odkrecana") wzgledem tylnej czesci
na lozysku.

UKLADY ODNIESIENIA (patrz forces/force_model6.py, core/state6.py)
-----------------------------------------------------------------
  B — uklad ciala = sekcja TYLNA (jej orientacje calkuje kwaternion,
      omega_B = [p, q, r]).
  S — uklad sekcji przedniej: B obrocony wokol wspolnej osi X o
      phi_rel = phi_fwd - phi_aft (stan x[15], dodatni zgodnie z p).

  Wektor zapisany w S ma w B wspolrzedne  v_B = R(phi) v_S,
      R(phi) = [[1, 0,  0 ],
                [0, c, -s ],
                [0, s,  c ]],   c = cos(phi_rel), s = sin(phi_rel)
  (kolumny R to osie S widziane w B: y_S = (0, c, s), z_S = (0, -s, c)).

CO ROBI
-------
  1. Przelicza stan lotu do ukladu S: kat natarcia i slizgu z obroconej
     predkosci poprzecznej, q_S, r_S z obroconych predkosci katowych, a jako
     predkosc przechylania podaje p_fwd.
  2. Wola efektor wewnetrzny (zwykle AeroSurfaceEffector z tablica DATCOM)
     w ukladzie S — z jego punktu widzenia stery sa "przykrecone do ciala".
  3. Obraca sily i momenty poprzeczne z powrotem do B. Moment przechylajacy
     (os X) dziala TYLKO na sekcje przednia -> ControlWrench.Mx_fwd, nie M[0].

KOMENDY — dwa tryby (command_frame)
-----------------------------------
  "section" — u to fizyczne wychylenia serw w ukladzie S (to, co realnie
              robi serwo). Sterownik sam musi uwzglednic phi_rel.
  "body"    — u to zadane wychylenia "rownowazne" w ukladzie B: efektor
              kompensuje faze (jak komputer pokladowy mierzacy kat obrotu
              glowicy), tak ze komenda d_pitch daje moment pitch w B
              niezaleznie od phi_rel. Roll (d_roll) zawsze w ukladzie S.

  Kompensacja w trybie "body": zadany moment w B to (Cm_d*dp, Cn_d*dy);
  w S potrzebny jest M_S = R^T M_B, wiec wychylenia sekcji:
      dp_S = c*dp + s*(Cn_d/Cm_d)*dy
      dy_S = -s*(Cm_d/Cn_d)*dp + c*dy
  Stosunek k = Cn_d/Cm_d bierzemy z tablicy efektora wewnetrznego (dla
  ukladu krzyzowego z DATCOM k ~ -1, test symetrii w test_tail_wing_control).

ROZDZIAL MOMENTU PRZECHYLAJACEGO (roll_direct_table)
----------------------------------------------------
  Cl_delta z DATCOM to moment CALEJ konfiguracji: bezposredni na sterach
  PLUS indukowany przez ich wiry na pletwach ogonowych (to on odwraca
  sterowanie rollem canardami). W jednej bryle to bez znaczenia, ale w
  dual-spin czesc bezposrednia dziala na sekcje PRZEDNIA, a indukowana na
  TYLNA. Dlatego:
    - roll_direct_table podana (pochodne z przebiegu DATCOM BEZ ogona):
          Mx_fwd = Cl_direct * delta_roll * qSd          (glowica)
          M[0]   = (Cl_total - Cl_direct) * delta_roll * qSd   (tyl)
    - brak tablicy: caly Cl_total na glowice + OSTRZEZENIE przy tworzeniu
      efektora (dla canardow z ogonem to moze byc nawet zly znak).
  Ograniczenie: interferencja na ogonie zalezy tez od phi_rel (uklad w linii
  vs panele ogona miedzy sterami, okres 90 deg) — tablice DATCOM sa liczone
  dla jednego ustawienia (roll_offset ogona z konfiguracji).
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Tuple

import numpy as np

from ..types import ControlWrench, FlightState
from .base import Effector

COMMAND_FRAMES = ("section", "body")


class RotatingSectionEffector(Effector):
    """Efektor wewnetrzny przeniesiony na obracajaca sie sekcje przednia."""

    def __init__(self, inner: Effector, command_frame: str = "section",
                 name: Optional[str] = None, roll_direct_table=None,
                 verbose: bool = True):
        if command_frame not in COMMAND_FRAMES:
            raise ValueError(f"RotatingSectionEffector: command_frame musi byc "
                             f"jednym z {COMMAND_FRAMES}, podano {command_frame!r}")
        self.inner = inner
        self.command_frame = command_frame
        self.name = name or f"{getattr(inner, 'name', 'effector')}@forward"
        self.channels: Tuple[str, ...] = tuple(getattr(inner, "channels", ()))
        self.roll_direct_table = roll_direct_table
        if roll_direct_table is None and verbose and getattr(inner, "table", None) is not None:
            print(f"[ctrl] UWAGA {self.name}: brak roll_direct_table — CALY Cl_delta "
                  f"(sterow + indukowany na ogonie) przykladam do sekcji przedniej. "
                  f"Dla sterow przed pletwami ogonowymi to przyblizenie moze miec "
                  f"nawet zly znak; podaj pochodne z przebiegu DATCOM bez ogona.")

    # ------------------------------------------------------------------ #
    @staticmethod
    def _rot(phi: float):
        return float(np.cos(phi)), float(np.sin(phi))

    @staticmethod
    def section_state(fs: FlightState) -> FlightState:
        """Stan lotu widziany z ukladu sekcji przedniej."""
        c, s = RotatingSectionEffector._rot(fs.phi_rel)
        V = fs.speed if fs.speed > 1e-6 else 1.0
        # predkosc w B z (alpha, beta): alpha = atan2(w, u), beta = asin(v/V)
        v = V * np.sin(fs.beta)
        u = V * np.cos(fs.beta) * np.cos(fs.alpha)
        w = V * np.cos(fs.beta) * np.sin(fs.alpha)
        v_s = c * v + s * w            # R^T
        w_s = -s * v + c * w
        alpha_s = float(np.arctan2(w_s, u))
        beta_s = float(np.arcsin(np.clip(v_s / V, -1.0, 1.0)))
        q_s = c * fs.q + s * fs.r
        r_s = -s * fs.q + c * fs.r
        return dataclasses.replace(fs, alpha=alpha_s, beta=beta_s,
                                   p=fs.p_fwd, q=q_s, r=r_s)

    def _ratio_cn_cm(self, fs_s: FlightState) -> float:
        """k = Cn_delta / Cm_delta z tablicy efektora wewnetrznego."""
        table = getattr(self.inner, "table", None)
        if table is not None and hasattr(table, "interp"):
            d = table.interp(fs_s.alpha, fs_s.mach)
            cm, cn = d.get("Cm_delta", 0.0), d.get("Cn_delta", 0.0)
            if abs(cm) > 1e-9 and abs(cn) > 1e-9:
                return cn / cm
        return -1.0                      # uklad krzyzowy DATCOM: Cn_d = -Cm_d

    def section_command(self, u: np.ndarray, fs: FlightState,
                        fs_s: Optional[FlightState] = None) -> np.ndarray:
        """Wychylenia w ukladzie sekcji odpowiadajace komendzie u."""
        u = np.asarray(u, dtype=float).copy()
        if self.command_frame == "section" or u.size < 2:
            return u
        c, s = self._rot(fs.phi_rel)
        k = self._ratio_cn_cm(fs_s if fs_s is not None else self.section_state(fs))
        dp, dy = u[0], u[1]
        u[0] = c * dp + s * k * dy
        u[1] = -s * dp / k + c * dy
        return u

    # ------------------------------------------------------------------ #
    def wrench(self, u: np.ndarray, fs: FlightState) -> ControlWrench:
        fs_s = self.section_state(fs)
        u_s = self.section_command(u, fs, fs_s)
        w = self.inner.wrench(u_s, fs_s)

        c, s = self._rot(fs.phi_rel)
        F, M = np.asarray(w.F, float), np.asarray(w.M, float)
        F_b = np.array([F[0], c * F[1] - s * F[2], s * F[1] + c * F[2]])

        # Roll: calkowity (sekcja) -> rozdzial na glowice i tyl
        mx_total = float(M[0] + w.Mx_fwd)
        mx_fwd, mx_aft = mx_total, 0.0
        if self.roll_direct_table is not None and u_s.size > 2 and fs.q_dyn > 0.0:
            cl_dir = self.roll_direct_table.interp(fs_s.alpha, fs_s.mach)["Cl_delta"]
            qSd = fs.q_dyn * float(self.inner.S_ref) * float(self.inner.d_ref)
            mx_fwd = cl_dir * float(np.deg2rad(u_s[2])) * qSd
            mx_aft = mx_total - mx_fwd
        M_b = np.array([mx_aft, c * M[1] - s * M[2], s * M[1] + c * M[2]])

        diag = dict(w.diag)
        diag.update({
            "phi_rel_deg": float(np.degrees(fs.phi_rel)),
            "d_pitch_sec": float(u_s[0]) if u_s.size > 0 else 0.0,
            "d_yaw_sec": float(u_s[1]) if u_s.size > 1 else 0.0,
            "M_ctrl_roll_fwd": float(mx_fwd),
            # Momenty w ukladzie ciala (nadpisuja wpisy efektora wewnetrznego,
            # ktore byly w ukladzie sekcji)
            "M_ctrl": float(M_b[1]), "M_ctrl_yaw": float(M_b[2]),
            "M_ctrl_roll": float(mx_aft),
        })
        return ControlWrench(F=F_b, M=M_b, diag=diag, Mx_fwd=float(mx_fwd))
