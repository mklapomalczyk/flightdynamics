"""
control/aerobrakes.py
=====================
Hamulce aerodynamiczne (control_type: aerobrakes): panele wysuwane
symetrycznie, kanal komendy "brake" = kat wysuniecia [deg] (0 = schowane).

SZKIELET (niezalezny od metody wyznaczenia wspolczynnikow)
----------------------------------------------------------
  komenda brake -> limit (0 .. max_deployment_deg) -> aktuator (np. limit
  predkosci wysuwania z sekcji actuator) -> wyszukanie przyrostu w
  IncrementTable (osie np. ("mach", "brake") albo ("mach", "alpha", "brake"))
  -> sily i momenty -> model 6DOF
  (control/increment_table.py: IncrementTable, IncrementTableEffector).
Tablica w pliku .npz (aerobrakes.aero_table w YAML, domyslnie
datcom_runs/<konfiguracja>/aerobrake_increments.npz). SPOSOB JEJ WYZNACZENIA
JEST OTWARTY. Przy symetrycznym wysuwaniu glowny jest przyrost oporu CA;
tablica moze zawierac tez pozostale wspolczynniki (np. zmiane statecznosci od
alfa albo — po dodaniu kanalow na panel — hamulce roznicowe).

placeholder_aerobrake_table — ZASTEPCZA: opor plyty
    dCA = n_paneli * cd_plyty * pole_panelu * sin(wysuniecie) / S_ref,
tylko do sprawdzenia lancucha sterowania (NIE do analiz).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .increment_table import IncrementTable, IncrementTableEffector, resolve_table_path

BRAKE_CHANNELS = ("brake",)


def placeholder_aerobrake_table(cfg, step_deg: float = 5.0) -> IncrementTable:
    """ZASTEPCZA tablica przyrostu oporu (plyta) — NIE do analiz."""
    ab = cfg.aerobrakes
    d = cfg.body.diameter
    S = np.pi * d ** 2 / 4
    brake = np.arange(0.0, ab.max_deployment_deg + 1e-9, step_deg)
    if brake[-1] < ab.max_deployment_deg - 1e-9:
        brake = np.append(brake, ab.max_deployment_deg)
    machs = cfg.flight_conditions.mach
    mach = np.array([min(machs), max(machs)], float)
    dca = ab.n_panels * ab.cd_plate * ab.panel_area * np.sin(np.radians(brake)) / S
    return IncrementTable(
        axes={"mach": mach, "brake": brake},
        coeffs={"CA": np.tile(dca, (len(mach), 1))},
        S_ref=S, d_ref=d, x_ref=ab.position_x,
        source="PLACEHOLDER: opor plyty n*Cd*A*sin(wysuniecie)/S_ref — NIE do analiz")


def aerobrake_effector(table: IncrementTable, geom, cfg) -> IncrementTableEffector:
    """Efektor hamulcow: kanal brake, limit 0 .. max_deployment_deg."""
    mx = cfg.aerobrakes.max_deployment_deg
    return IncrementTableEffector(
        table, geom.S_ref, geom.d_ref, channels=BRAKE_CHANNELS,
        limits={"brake": (0.0, mx)}, xcg_default=cfg.mass.xcg_ref, name="aerobrakes")


def build_aerobrakes_control(cfg, geom, commander, table: Optional[IncrementTable] = None):
    """
    ControlSystem dla control_type: aerobrakes: commander (kanal brake) ->
    aktuator z sekcji actuator -> efektor tablicowy hamulcow.
    table None: plik z aerobrakes.aero_table (domyslnie
    datcom_runs/<konfiguracja>/aerobrake_increments.npz).
    """
    from .system import ControlSystem, build_actuator_from_config
    if getattr(cfg, "control_type", None) != "aerobrakes" or cfg.aerobrakes is None:
        raise ValueError("build_aerobrakes_control: wymaga control_type: aerobrakes")
    if table is None:
        path = resolve_table_path(cfg, cfg.aerobrakes.aero_table, "aerobrake_increments.npz")
        if not path.exists():
            raise FileNotFoundError(
                f"Brak tablicy przyrostow hamulcow: {path}\n"
                f"Wypelnij IncrementTable wybrana metoda i zapisz (table.save(path)); do "
                f"sprawdzenia lancucha: placeholder_aerobrake_table(cfg).save(path).")
        table = IncrementTable.load(path)
    act = build_actuator_from_config(getattr(cfg, "actuator", None), n_channels=1)
    return ControlSystem(commander, act, [aerobrake_effector(table, geom, cfg)])
