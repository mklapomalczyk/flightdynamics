"""
control/increment_table.py
==========================
Wspolny SZKIELET sterowania tablicowego: komenda -> wyszukanie przyrostu
wspolczynnikow aerodynamicznych w tablicy -> sily i momenty do modelu 6DOF.

Uzywany przez ruchomy nos (control/movable_nose.py) i aerohamulce
(control/aerobrakes.py). Celowo NIE zalezy od metody wyznaczenia tablicy:
DATCOM, CFD, tunel, program panelowy, wzory — kazda metoda ma tylko
wypelnic IncrementTable (i zapisac ja do pliku .npz).

FORMAT TABLICY (IncrementTable)
-------------------------------
  axes   : uporzadkowane osie siatki {nazwa: wartosci rosnaco}, np.
             ("mach", "alpha", "beta", "d_pitch", "d_yaw")  — ruchomy nos,
             ("mach", "brake")                              — aerohamulce.
           Osie stanu lotu: "mach" [-], "alpha" [deg], "beta" [deg].
           Pozostale osie to KANALY STEROWANIA (nazwy jak w komendzie),
           w jednostkach komendy (np. deg wychylenia).
           Brak osi = zalozenie, ze przyrost od niej nie zalezy.
  coeffs : {nazwa: tablica o ksztalcie siatki} — dowolny podzbior
           CN, CY, CA, CM, CLN, CLL; brakujace = 0.
           To PRZYROSTY wzgledem konfiguracji pasywnej (nos niewychylony,
           hamulce schowane), ktora jest juz w pasywnej aerodynamice modelu.
  S_ref, d_ref : normalizacja (jak pasywna aero: pole przekroju, SREDNICA).
  x_ref  : punkt odniesienia momentow [m od nosa]; efektor przenosi moment
           do biezacego srodka masy.
  source : opis metody (trafia do logow, zeby bylo wiadomo, skad dane).
  fidelity : poziom wiarygodnosci metody (FIDELITY_LEVELS), uzywany przez
           etap przesiewowy (control/screening.py) do automatycznego
           kwalifikowania konfiguracji do CFD:
             screening_low    — metoda uproszczona (inzynierska) z parametrami
                                niepewnosci; zawsze kwalifikuje do CFD,
             screening_datcom — DATCOM w zakresie waznosci metody,
             cfd, experiment  — dane wysokiej wiernosci.
  params : parametry metody (np. parametry niepewnosci), zapisywane z tablica.

TABLICA PANELU (PanelIncrementEffector)
---------------------------------------
Dla N identycznych paneli rozmieszczonych po obwodzie (np. hamulce) tablica
opisuje JEDEN panel w polozeniu referencyjnym (na gorze, PHI = 0); osie
alpha/beta sa w ukladzie panelu. Efektor obraca stan lotu do ukladu kazdego
panelu, sumuje obciazenia i obraca je z powrotem (superpozycja paneli).

KONWENCJA (DATCOM, uklad ciala X-przod, Y-prawo, Z-dol)
-------------------------------------------------------
  CN > 0 -> sila w -Z (do gory), CY > 0 -> +Y, CA > 0 -> -X (opor),
  CM > 0 nos w gore (+My), CLN > 0 nos w prawo (+Mz), CLL > 0 -> +Mx.
  F = qS (-CA, CY, -CN),  M_ref = qSd (CLL, CM, CLN),
  M_cg = M_ref + r x F,   r = (xcg - x_ref, 0, 0).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .effectors.base import Effector
from .types import ControlWrench, FlightState

COEFF_KEYS = ("CN", "CY", "CA", "CM", "CLN", "CLL")
STATE_AXES = ("mach", "alpha", "beta")
FIDELITY_LEVELS = ("screening_low", "screening_datcom", "cfd", "experiment", "unspecified")


@dataclass
class IncrementTable:
    axes:   Dict[str, np.ndarray]
    coeffs: Dict[str, np.ndarray]
    S_ref:  float
    d_ref:  float
    x_ref:  float
    source: str = ""
    fidelity: str = "unspecified"
    params: Dict[str, float] = field(default_factory=dict)
    _ip: Optional[dict] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.fidelity not in FIDELITY_LEVELS:
            raise ValueError(f"IncrementTable: fidelity '{self.fidelity}' spoza {FIDELITY_LEVELS}")
        self.params = {k: float(v) for k, v in dict(self.params).items()}
        self.axes = {k: np.asarray(v, float) for k, v in self.axes.items()}
        self.coeffs = {k: np.asarray(v, float) for k, v in self.coeffs.items()}
        shape = tuple(len(g) for g in self.axes.values())
        for name, g in self.axes.items():
            if g.ndim != 1 or len(g) < 2 or np.any(np.diff(g) <= 0):
                raise ValueError(f"IncrementTable: os '{name}' musi byc 1D, rosnaca, >= 2 punkty")
        for k, v in self.coeffs.items():
            if k not in COEFF_KEYS:
                raise ValueError(f"IncrementTable: nieznany wspolczynnik '{k}' (dozwolone {COEFF_KEYS})")
            if v.shape != shape:
                raise ValueError(f"IncrementTable: '{k}' ma ksztalt {v.shape}, siatka {shape}")
        if self.S_ref <= 0 or self.d_ref <= 0:
            raise ValueError("IncrementTable: S_ref i d_ref musza byc > 0")
        self._build()

    def _build(self):
        grid = tuple(self.axes.values())
        self._ip = {k: RegularGridInterpolator(grid, v, method="linear", bounds_error=False,
                                               fill_value=None)
                    for k, v in self.coeffs.items()}

    def __getstate__(self):
        s = self.__dict__.copy(); s["_ip"] = None; return s

    def __setstate__(self, st):
        self.__dict__.update(st); self._build()

    @property
    def axis_names(self) -> Tuple[str, ...]:
        return tuple(self.axes.keys())

    def lookup(self, values: Dict[str, float]) -> Dict[str, float]:
        """
        Wspolczynniki w punkcie. values musi zawierac wszystkie osie tablicy;
        argumenty poza siatka sa PRZYCINANE do brzegu (bez ekstrapolacji —
        ta sama zasada co ControlDerivTable).
        """
        pt = []
        for name, g in self.axes.items():
            if name not in values:
                raise KeyError(f"IncrementTable: brak wartosci dla osi '{name}'")
            pt.append(float(np.clip(values[name], g[0], g[-1])))
        pt = np.array([pt])
        out = {k: 0.0 for k in COEFF_KEYS}
        out.update({k: float(ip(pt)[0]) for k, ip in self._ip.items()})
        return out

    # ---- plik .npz ---------------------------------------------------- #
    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"axes": list(self.axes.keys()), "coeffs": list(self.coeffs.keys()),
                "S_ref": self.S_ref, "d_ref": self.d_ref, "x_ref": self.x_ref,
                "source": self.source, "fidelity": self.fidelity, "params": self.params,
                "format": "flightsim.increment_table.v1"}
        arrays = {f"axis__{k}": v for k, v in self.axes.items()}
        arrays.update({f"coeff__{k}": v for k, v in self.coeffs.items()})
        np.savez_compressed(path, meta=json.dumps(meta), **arrays)
        return path

    @classmethod
    def load(cls, path) -> "IncrementTable":
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            axes = {k: z[f"axis__{k}"] for k in meta["axes"]}
            coeffs = {k: z[f"coeff__{k}"] for k in meta["coeffs"]}
        return cls(axes=axes, coeffs=coeffs, S_ref=float(meta["S_ref"]),
                   d_ref=float(meta["d_ref"]), x_ref=float(meta["x_ref"]),
                   source=str(meta.get("source", "")),
                   fidelity=str(meta.get("fidelity", "unspecified")),
                   params=dict(meta.get("params", {})))


# ---------------------------------------------------------------------------
class IncrementTableEffector(Effector):
    """
    Komenda -> przyrost z IncrementTable -> ControlWrench (uklad ciala).

    channels : nazwy kanalow komendy w kolejnosci u (u[i] = channels[i]);
               kanal musi byc osia tablicy, chyba ze tablica od niego nie
               zalezy (wtedy jest tylko limitowany i logowany).
    limits   : {kanal: (min, max)} — przyciecie komendy.
    cone     : (kanal_a, kanal_b, max) — dodatkowy limit sqrt(a^2 + b^2) <= max
               (np. przegub dwuosiowy nosa).
    subtract_zero : odejmuje wartosc tablicy przy wszystkich kanalach = 0,
               zeby brak wychylenia dawal DOKLADNIE zero (odpornosc na
               niezerowe przesuniecie z metody generowania tablicy).
    """

    def __init__(self, table: IncrementTable, S_ref: float, d_ref: float,
                 channels: Sequence[str], limits: Optional[Dict[str, Tuple[float, float]]] = None,
                 cone: Optional[Tuple[str, str, float]] = None, xcg_default: float = 0.0,
                 subtract_zero: bool = True, name: str = "table_effector"):
        if abs(d_ref - table.d_ref) > 0.05 * d_ref or abs(S_ref - table.S_ref) > 0.05 * S_ref:
            raise ValueError(f"{name}: normalizacja tablicy (S_ref={table.S_ref}, d_ref="
                             f"{table.d_ref}) inna niz modelu (S_ref={S_ref}, d_ref={d_ref})")
        self.table, self.S_ref, self.d_ref = table, float(S_ref), float(d_ref)
        self.channels = tuple(channels)
        self.limits = dict(limits or {})
        self.cone = cone
        self.xcg_default = float(xcg_default)
        self.subtract_zero = bool(subtract_zero)
        self.name = name
        unknown = [a for a in table.axis_names if a not in STATE_AXES and a not in self.channels]
        if unknown:
            raise ValueError(f"{name}: osie tablicy {unknown} nie sa ani stanem lotu "
                             f"{STATE_AXES}, ani kanalem {self.channels}")

    def commands(self, u: np.ndarray) -> Dict[str, float]:
        u = np.asarray(u, float)
        c = {ch: (float(u[i]) if u.size > i else 0.0) for i, ch in enumerate(self.channels)}
        # Najpierw stozek (zachowuje kierunek wychylenia), potem limity osi.
        if self.cone is not None:
            a, b, mx = self.cone
            mag = np.hypot(c.get(a, 0.0), c.get(b, 0.0))
            if mag > mx > 0.0:
                c[a], c[b] = c[a] * mx / mag, c[b] * mx / mag
        for ch, (lo, hi) in self.limits.items():
            if ch in c:
                c[ch] = float(np.clip(c[ch], lo, hi))
        return c

    def coeffs(self, fs: FlightState, cmd: Dict[str, float]) -> Dict[str, float]:
        vals = {"mach": fs.mach, "alpha": np.degrees(fs.alpha), "beta": np.degrees(fs.beta)}
        vals.update(cmd)
        c = self.table.lookup(vals)
        if self.subtract_zero:
            c0 = self.table.lookup({**vals, **{ch: 0.0 for ch in self.channels}})
            c = {k: c[k] - c0[k] for k in COEFF_KEYS}
        return c

    def wrench(self, u: np.ndarray, fs: FlightState) -> ControlWrench:
        cmd = self.commands(u)
        diag = {f"{ch}_act": v for ch, v in cmd.items()}
        if fs.q_dyn <= 0.0:
            return ControlWrench(diag=diag)
        c = self.coeffs(fs, cmd)
        qS = fs.q_dyn * self.S_ref
        qSd = qS * self.d_ref
        F = np.array([-c["CA"] * qS, c["CY"] * qS, -c["CN"] * qS])
        M = np.array([c["CLL"] * qSd, c["CM"] * qSd, c["CLN"] * qSd])
        xcg = fs.xcg if fs.xcg > 0.0 else self.xcg_default
        M = M + np.cross(np.array([xcg - self.table.x_ref, 0.0, 0.0]), F)
        diag.update({"M_ctrl": float(M[1]), "M_ctrl_yaw": float(M[2]),
                     "M_ctrl_roll": float(M[0]), "F_ctrl_x": float(F[0])})
        return ControlWrench(F=F, M=M, diag=diag)


def rot_x(phi_rad: float) -> np.ndarray:
    """Obrot wokol osi X o PHI (PHI od gory, zgodnie z ruchem wskazowek zegara
    patrzac od tylu): wektor w ukladzie panelu (panel na gorze) -> uklad ciala."""
    c, s = np.cos(phi_rad), np.sin(phi_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def body_velocity_dir(alpha_rad: float, beta_rad: float) -> np.ndarray:
    """Kierunek predkosci w ukladzie ciala (X przod, Y prawo, Z dol)."""
    return np.array([np.cos(beta_rad) * np.cos(alpha_rad), np.sin(beta_rad),
                     np.cos(beta_rad) * np.sin(alpha_rad)])


class PanelIncrementEffector(Effector):
    """
    N paneli z JEDNA tablica panelu referencyjnego (PHI = 0, na gorze).

    panel_angles_deg : PHI kazdego panelu [deg] (od gory, zgodnie z ruchem
                       wskazowek zegara patrzac od tylu — jak PHIF w DATCOM).
    channels         : kanaly komendy (u[i] = channels[i]).
    mixer            : macierz (n_paneli x n_kanalow): wychylenie panelu =
                       mixer @ u, potem przyciecie do panel_limits.
    panel_axis       : nazwa osi wychylenia w tablicy (np. "brake").
    Pomija interferencje miedzy panelami (superpozycja) — swiadome
    uproszczenie etapu przesiewowego.
    """

    def __init__(self, table: IncrementTable, S_ref: float, d_ref: float,
                 panel_angles_deg: Sequence[float], channels: Sequence[str],
                 mixer, panel_limits: Tuple[float, float], panel_axis: str = "brake",
                 channel_limits: Optional[Dict[str, Tuple[float, float]]] = None,
                 xcg_default: float = 0.0, name: str = "panel_effector"):
        if abs(d_ref - table.d_ref) > 0.05 * d_ref or abs(S_ref - table.S_ref) > 0.05 * S_ref:
            raise ValueError(f"{name}: normalizacja tablicy (S_ref={table.S_ref}, d_ref="
                             f"{table.d_ref}) inna niz modelu (S_ref={S_ref}, d_ref={d_ref})")
        unknown = [a for a in table.axis_names if a not in STATE_AXES and a != panel_axis]
        if unknown or panel_axis not in table.axis_names:
            raise ValueError(f"{name}: tablica panelu musi miec os '{panel_axis}' i osie stanu "
                             f"{STATE_AXES} (nadmiarowe: {unknown})")
        self.table, self.S_ref, self.d_ref = table, float(S_ref), float(d_ref)
        self.phi = np.radians(np.asarray(panel_angles_deg, float))
        self.R = [rot_x(p) for p in self.phi]
        self.channels = tuple(channels)
        self.mixer = np.asarray(mixer, float).reshape(len(self.phi), len(self.channels))
        self.panel_limits = (float(panel_limits[0]), float(panel_limits[1]))
        self.panel_axis = panel_axis
        self.channel_limits = dict(channel_limits or {})
        self.xcg_default = float(xcg_default)
        self.name = name

    def commands(self, u: np.ndarray) -> Dict[str, float]:
        u = np.asarray(u, float)
        return {ch: float(np.clip(u[i] if u.size > i else 0.0,
                                  *self.channel_limits.get(ch, (-np.inf, np.inf))))
                for i, ch in enumerate(self.channels)}

    def panel_deflections(self, u: np.ndarray) -> np.ndarray:
        c = self.commands(u)
        v = np.array([c[ch] for ch in self.channels])
        return np.clip(self.mixer @ v, *self.panel_limits)

    def panel_coeffs(self, fs: FlightState, R: np.ndarray, delta: float) -> Dict[str, float]:
        """Przyrost wspolczynnikow panelu w JEGO ukladzie (wzgledem delta = 0)."""
        vP = R.T @ body_velocity_dir(fs.alpha, fs.beta)
        vals = {"mach": fs.mach, "alpha": float(np.degrees(np.arctan2(vP[2], vP[0]))),
                "beta": float(np.degrees(np.arcsin(np.clip(vP[1], -1.0, 1.0))))}
        c = self.table.lookup({**vals, self.panel_axis: delta})
        c0 = self.table.lookup({**vals, self.panel_axis: 0.0})
        return {k: c[k] - c0[k] for k in COEFF_KEYS}

    def wrench(self, u: np.ndarray, fs: FlightState) -> ControlWrench:
        cmd = self.commands(u)
        dl = self.panel_deflections(u)
        diag = {f"{ch}_act": v for ch, v in cmd.items()}
        diag.update({f"{self.panel_axis}_{i + 1}_act": float(d) for i, d in enumerate(dl)})
        if fs.q_dyn <= 0.0:
            return ControlWrench(diag=diag)
        qS = fs.q_dyn * self.S_ref
        qSd = qS * self.d_ref
        F = np.zeros(3)
        M = np.zeros(3)
        for R, d in zip(self.R, dl):
            if d == 0.0:
                continue
            c = self.panel_coeffs(fs, R, float(d))
            F += R @ np.array([-c["CA"] * qS, c["CY"] * qS, -c["CN"] * qS])
            M += R @ np.array([c["CLL"] * qSd, c["CM"] * qSd, c["CLN"] * qSd])
        xcg = fs.xcg if fs.xcg > 0.0 else self.xcg_default
        M = M + np.cross(np.array([xcg - self.table.x_ref, 0.0, 0.0]), F)
        diag.update({"M_ctrl": float(M[1]), "M_ctrl_yaw": float(M[2]),
                     "M_ctrl_roll": float(M[0]), "F_ctrl_x": float(F[0])})
        return ControlWrench(F=F, M=M, diag=diag)


def resolve_table_path(cfg, path_in_cfg: Optional[str], default_name: str) -> Path:
    """Sciezka tablicy z YAML (wzgledem katalogu FlightSim) albo domyslna
    datcom_runs/<konfiguracja>/<default_name>."""
    root = Path(__file__).resolve().parent.parent
    if path_in_cfg:
        p = Path(path_in_cfg)
        return p if p.is_absolute() else root / p
    return root / "datcom_runs" / cfg.name / default_name
