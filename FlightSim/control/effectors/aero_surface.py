"""
control/effectors/aero_surface.py
==================================
Efektor sterowania AERODYNAMICZNEGO (canardy, stery ogonowe).

Momenty liczone z pochodnych C*_delta zmierzonych w DATCOM (sweep wychylen,
patrz control/derivatives.py oraz aero.py::get_control_derivatives).

KONWENCJA ZNAKOW — wyprowadzona z kodu, nie z pamieci
-----------------------------------------------------
Uklad osi: X-przod, Y-prawo, Z-dol.
  alpha = atan2(w, u)                        (forces/force_model6.py)
  dw_dt = FZ/m + q*u - p*v   => dodatnie q zwieksza w => zwieksza alpha
  dq_dt = MY/Iyy + ...       => dodatnie MY zwieksza alpha ("nos w gore")

Stad przyjeta konwencja v1:
  + d_pitch -> + MY -> alpha rosnie
  + d_yaw   -> + MZ -> r rosnie ("nos w prawo"); UWAGA: dbeta/dt ~ -r,
               wiec beta wtedy MALEJE. To ta sama inwersja recznosci, ktora
               jest opisana w forces/force_model6.py przy MA_yaw — i
               najczestsze zrodlo bledu znaku w tym projekcie.
  + d_roll  -> + MX -> p rosnie (prawe skrzydlo w dol)

Znak POCHODNYCH nie jest tu narzucany — bierzemy go wprost z pomiaru DATCOM.
Weryfikacja (a nie zalozenie) w tests/test_control_signs.py:
  1. canardy sa PRZED srodkiem ciezkosci, wiec Cm_delta musi miec znak
     PRZECIWNY do Cm_alpha (efekt destabilizujacy),
  2. test na zamrozonym stanie: +d_pitch => dq_dt > 0 itd.,
  3. kontrola symetrii Cn_delta ~ -Cm_delta dla ukladu krzyzowego.
Jesli ktorykolwiek nie przechodzi — poprawiamy PANEL_PATTERNS, nie znak tutaj.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np

from ..derivatives import ControlDerivTable
from ..types import ControlWrench, FlightState
from .base import Effector

CHANNELS: Tuple[str, ...] = ("d_pitch", "d_yaw", "d_roll")


class StaleLrefError(ValueError):
    """Tablica sterowania w innej normalizacji LREF niz model (stary deck)."""


class AeroSurfaceEffector(Effector):
    """
    Powierzchnie sterowe o skutecznosci z tablic DATCOM.

    M = C*_delta(alpha, Mach) * delta[rad] * q_dyn * S_ref * d_ref
    F = C*_delta(alpha, Mach) * delta[rad] * q_dyn * S_ref
    """

    channels = CHANNELS

    def __init__(self, table: ControlDerivTable,
                 S_ref: float | None = None, d_ref: float | None = None,
                 name: str = "canards"):
        """
        S_ref / d_ref: MUSZA byc te same, ktorych uzywa pasywna aerodynamika
        w models/aerodynamics.py (czyli geom.S_ref i geom.d_ref), inaczej
        moment sterowania i moment przywracajacy licza sie w dwoch roznych
        skalach i porownywanie ich nie ma sensu.

        PULAPKA LREF (historia): DATCOM normalizuje CM przez LREF. Stary
        generator podawal LREF = dlugosc kadluba (1.285 m dla 70mm), a model
        6DOF mnozy wspolczynniki momentu przez SREDNICE (0.070 m) — czynnik
        ~18. Od poprawki LREF (generator: LREF = srednica, aero.py odrzuca
        stare tablice pasywne) obie strony bilansu sa w tej samej normalizacji.

        Ta klasa pilnuje tego samego dla STEROWANIA: jesli d_ref, przez ktore
        mnozymy, rozni sie od LREF, ktorym znormalizowano tablice (table.d_ref)
        o wiecej niz 5%, rzucamy StaleLrefError — inaczej stary plik
        datcom_ctrl_*.out po cichu dawalby moment sterowania ~18x za maly
        (canardy) albo za duzy. Furtka diagnostyczna, jak w aero.py:
        FLIGHTSIM_ALLOW_STALE_LREF=1.
        """
        self.table = table
        self.S_ref = float(S_ref if S_ref is not None else table.S_ref)
        self.d_ref = float(d_ref if d_ref is not None else table.d_ref)
        self.name = name
        if self.S_ref <= 0.0 or self.d_ref <= 0.0:
            raise ValueError("AeroSurfaceEffector: S_ref i d_ref musza byc > 0")

        tab_d = float(getattr(table, "d_ref", 0.0) or 0.0)
        if (tab_d > 0.0 and abs(self.d_ref - tab_d) > 0.05 * self.d_ref
                and os.environ.get("FLIGHTSIM_ALLOW_STALE_LREF") != "1"):
            raise StaleLrefError(
                f"AeroSurfaceEffector '{name}': tablica pochodnych sterowania "
                f"znormalizowana przez LREF={tab_d} m, a efektor mnozy przez "
                f"d_ref={self.d_ref} m ({tab_d / self.d_ref:.1f}x rozbieznosci).\n"
                f"To najpewniej wynik ze STAREGO decka (LREF = dlugosc kadluba). "
                f"Przelicz na Windows:\n"
                f"    python run_control_datcom.py ctrl --case <konfiguracja> --run\n"
                f"(diagnostycznie mozna pominac: FLIGHTSIM_ALLOW_STALE_LREF=1)")

    @classmethod
    def from_geometry(cls, table: ControlDerivTable, geom,
                      name: str = "canards") -> "AeroSurfaceEffector":
        """
        Zalecany sposob tworzenia: bierze S_ref/d_ref z geometrii modelu 6DOF,
        czyli dokladnie te wartosci, ktorymi posluguje sie pasywna aero.
        """
        return cls(table, S_ref=geom.S_ref, d_ref=geom.d_ref, name=name)

    def wrench(self, u: np.ndarray, fs: FlightState) -> ControlWrench:
        u = np.asarray(u, dtype=float)
        # Brak cisnienia dynamicznego => brak sterowania aerodynamicznego.
        # (Np. na szynie przy v=0 albo po apogeum przy bardzo malej predkosci.)
        if fs.q_dyn <= 0.0 or u.size == 0:
            return ControlWrench(diag=self._diag(u, 0.0, 0.0, 0.0))

        d = np.deg2rad(u)
        c = self.table.interp(fs.alpha, fs.mach)

        qS  = fs.q_dyn * self.S_ref
        qSd = qS * self.d_ref

        d_pitch = d[0] if len(d) > 0 else 0.0
        d_yaw   = d[1] if len(d) > 1 else 0.0
        d_roll  = d[2] if len(d) > 2 else 0.0

        Mx = c["Cl_delta"] * d_roll  * qSd
        My = c["Cm_delta"] * d_pitch * qSd
        Mz = c["Cn_delta"] * d_yaw   * qSd

        # Sily w ukladzie ciala (X-przod, Y-prawo, Z-dol), w tej samej
        # konwencji co pasywna aerodynamika w forces/force_model6.py:
        #   FA_z = -aero.FA_z  ->  dodatnie CN dziala w -Z ("do gory"),
        #   FA_y = +CY*qS      ->  dodatnie CY dziala w +Y.
        # Wczesniej bylo Fz = +CN*delta*qS (z komentarzem "ten sam kierunek co
        # CN aerodynamiczne") — ale model sil NEGUJE CN, a sterowania juz nie,
        # wiec sila normalna od sterow miala odwrotny znak niz pasywna i
        # niespojny z momentem: dla canarda (Cm_d>0, CN_d>0, przed xcg) sila
        # do gory musi dawac nos do gory, czyli Fz < 0 przy My > 0.
        # Wykryte testem obrotu wektorow (tests/test_rotating_section.py).
        Fz = -c["CN_delta"] * d_pitch * qS
        Fy = c["CY_delta"] * d_yaw   * qS

        return ControlWrench(
            F=np.array([0.0, Fy, Fz]),
            M=np.array([Mx, My, Mz]),
            diag=self._diag(u, Mx, My, Mz),
        )

    @staticmethod
    def _diag(u, Mx, My, Mz) -> dict:
        g = lambda i: float(u[i]) if len(u) > i else 0.0
        return {
            "d_pitch_act": g(0), "d_yaw_act": g(1), "d_roll_act": g(2),
            "M_ctrl_roll": float(Mx), "M_ctrl": float(My),
            "M_ctrl_yaw": float(Mz),
        }
