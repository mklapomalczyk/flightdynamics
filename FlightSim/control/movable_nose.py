"""
control/movable_nose.py
=======================
Ruchomy nos (control_type: movable_nose): ostroluk wychylany wzgledem kadluba
na przegubie dwuosiowym (kanaly d_pitch, d_yaw).

SZKIELET (niezalezny od metody wyznaczenia wspolczynnikow)
----------------------------------------------------------
  komenda (d_pitch, d_yaw) -> limit (stozek max_deflection_deg)
  -> wyszukanie przyrostu w IncrementTable (osie mach, alpha, beta,
     d_pitch, d_yaw) -> sily i momenty -> model 6DOF
  (control/increment_table.py: IncrementTable, IncrementTableEffector).
Tablica jest w pliku .npz (movable_nose.aero_table w YAML, domyslnie
datcom_runs/<konfiguracja>/nose_increments.npz). SPOSOB JEJ WYZNACZENIA JEST
OTWARTY — kazda metoda ma tylko wypelnic IncrementTable.

METODA UPROSZCZONA (etap przesiewowy, fidelity = screening_low)
----------------------------------------------------------------
  screening_nose_table(cfg, carryover=k) — model "sam nos przy lokalnym
  kacie alfa+delta" (teoria smuklego ciala: CN = sin 2alfa, CP 0.466 L)
  z PRZENOSZENIEM SILY NA KADLUB za przegubem:
    k = 0 — sam nos: przyrost sily normalnej nosa dziala na ramieniu do
            srodka masy (GORNE ograniczenie autorytetu),
    k = 1 — teoria smuklego ciala dla kadluba o stalym przekroju za
            przegubem: sila normalna calego kadluba zalezy tylko od kata
            przy podstawie, wiec kadlub tuz za przegubem odbiera przyrost
            sily nosa — zostaje para sil o ramieniu (przegub - CP nosa)
            (DOLNE ograniczenie).
  Rzeczywisty (lepki) przeplyw jest pomiedzy; k jest parametrem
  niepewnosci (NOSE_PARAM_RANGES), ktory wyznaczy CFD. Pomija wiry z nosa
  na statecznikach przy duzym alfa+delta.
  * NoseAloneLoadModel + build_nose_table — ten sam model "sam nos" z danymi
    z DATCOM dla samego nosa w sweepie alfa (run_control_datcom.py nose).
    DATCOM 97 nie opisuje nosa wygietego (przekroje kadluba zawsze na osi),
    stad przyblizenie: nos wychylony o delta przy alfa rakiety ma lokalny kat
    alfa+delta; pomija wplyw wygietego nosa na reszte kadluba i ogon.

KONWENCJA (jak canardy): +d_pitch = czubek w gore -> nos w gore (+My),
+d_yaw = czubek w prawo -> nos w prawo (+Mz).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .increment_table import IncrementTable, IncrementTableEffector, resolve_table_path

NOSE_KEYS = ("CN", "CA", "CM")
NOSE_CHANNELS = ("d_pitch", "d_yaw")
# Parametry niepewnosci metody uproszczonej: zakres i wartosc nominalna.
NOSE_PARAM_RANGES = {"carryover": (0.0, 1.0)}
NOSE_PARAM_NOMINAL = {"carryover": 0.5}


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


class NoseAloneLoadModel:
    """
    Model "sam nos przy lokalnym kacie": obciazenie nosa wychylonego o
    (d_pitch, d_yaw) z tablicy samego nosa (NoseAeroTable: CN, CA, CM wzgledem
    przegubu od lokalnego calkowitego alfa). Uzywany jako GENERATOR tablicy
    przyrostow (generate_nose_increment_table), nie bezposrednio w locie.

    Predkosc w ukladzie nosa v_N = R_BN^T v_B, R_BN = Rz(d_yaw) Ry(d_pitch);
    F_N = qS (-CA, -CN cy, -CN cz), M_N = qSd CM (0, cz, -cy) wzgledem przegubu;
    F_B = R_BN F_N, M_B = R_BN M_N + r x F_B, r = (x_ref - przegub, 0, 0).
    """

    def __init__(self, table: NoseAeroTable, S_ref: float, d_ref: float,
                 hinge_x: Optional[float] = None):
        self.table, self.S_ref, self.d_ref = table, float(S_ref), float(d_ref)
        self.hinge_x = float(hinge_x if hinge_x is not None else table.hinge_x)

    def load(self, mach, alpha_deg, beta_deg, d_pitch_deg, d_yaw_deg, x_ref):
        """(F, M wzgledem x_ref) przy q = 1 Pa, w ukladzie ciala."""
        a, b = np.radians(alpha_deg), np.radians(beta_deg)
        vB = np.array([np.cos(b) * np.cos(a), np.sin(b), np.cos(b) * np.sin(a)])
        R = nose_rotation(np.radians(d_pitch_deg), np.radians(d_yaw_deg))
        vN = R.T @ vB
        vt = float(np.hypot(vN[1], vN[2]))
        alpha_t = float(np.degrees(np.arctan2(vt, vN[0])))
        cy, cz = (vN[1] / vt, vN[2] / vt) if vt > 1e-12 else (0.0, 0.0)
        c = self.table.interp(alpha_t, mach)
        F_N = self.S_ref * np.array([-c["CA"], -c["CN"] * cy, -c["CN"] * cz])
        M_N = c["CM"] * self.S_ref * self.d_ref * np.array([0.0, cz, -cy])
        F_B = R @ F_N
        M_B = R @ M_N + np.cross(np.array([x_ref - self.hinge_x, 0.0, 0.0]), F_B)
        return F_B, M_B


def generate_nose_increment_table(model: NoseAloneLoadModel, mach, alpha_deg, beta_deg,
                                  d_pitch_deg, d_yaw_deg, x_ref: float,
                                  source: str = "", carryover: float = 0.0,
                                  carryover_x: Optional[float] = None,
                                  fidelity: str = "screening_low") -> IncrementTable:
    """
    IncrementTable (przyrost wzgledem nosa niewychylonego) z modelu obciazenia nosa.
    carryover = k: kadlub za przegubem odbiera -k * (przyrost sily NORMALNEJ
    nosa), przylozone w carryover_x (domyslnie przegub — teoria smuklego ciala).
    """
    kc = float(carryover)
    xc = float(carryover_x if carryover_x is not None else model.hinge_x)
    r_c = np.array([x_ref - xc, 0.0, 0.0])
    ax = {"mach": np.asarray(mach, float), "alpha": np.asarray(alpha_deg, float),
          "beta": np.asarray(beta_deg, float), "d_pitch": np.asarray(d_pitch_deg, float),
          "d_yaw": np.asarray(d_yaw_deg, float)}
    shape = tuple(len(v) for v in ax.values())
    out = {k: np.zeros(shape) for k in ("CN", "CY", "CA", "CM", "CLN", "CLL")}
    S, d = model.S_ref, model.d_ref
    for i, M in enumerate(ax["mach"]):
        for j, a in enumerate(ax["alpha"]):
            for k, b in enumerate(ax["beta"]):
                F0, M0 = model.load(M, a, b, 0.0, 0.0, x_ref)
                for l, dp in enumerate(ax["d_pitch"]):
                    for m, dy in enumerate(ax["d_yaw"]):
                        F1, M1 = model.load(M, a, b, dp, dy, x_ref)
                        dF, dM = F1 - F0, M1 - M0
                        if kc != 0.0:
                            Fr = -kc * np.array([0.0, dF[1], dF[2]])
                            dF, dM = dF + Fr, dM + np.cross(r_c, Fr)
                        idx = (i, j, k, l, m)
                        out["CA"][idx], out["CY"][idx], out["CN"][idx] = -dF[0] / S, dF[1] / S, -dF[2] / S
                        out["CLL"][idx], out["CM"][idx], out["CLN"][idx] = (
                            dM[0] / (S * d), dM[1] / (S * d), dM[2] / (S * d))
    return IncrementTable(axes=ax, coeffs=out, S_ref=S, d_ref=d, x_ref=float(x_ref),
                          source=source, fidelity=fidelity,
                          params={"carryover": kc, "carryover_x": xc})


def screening_nose_table(cfg, carryover: float = NOSE_PARAM_NOMINAL["carryover"],
                         step_deg: float = 2.0, max_angle_deg: float = 10.0,
                         carryover_x: Optional[float] = None) -> IncrementTable:
    """
    Metoda uproszczona (fidelity = screening_low): teoria smuklego ciala
    (CN = sin 2alfa, CP 0.466 L) + model "sam nos alfa+delta" + przenoszenie
    sily na kadlub za przegubem (carryover = k, patrz opis modulu).
    Mach nie wplywa (2 punkty siatki).
    """
    d = cfg.body.diameter
    L = cfg.body.nose.length
    mn = cfg.movable_nose
    nt = slender_body_nose_table(L, d, hinge_x=mn.hinge_x if mn else L)
    model = NoseAloneLoadModel(nt, S_ref=np.pi * d ** 2 / 4, d_ref=d)
    ang = np.arange(-max_angle_deg, max_angle_deg + 1e-9, step_deg)
    dmax = mn.max_deflection_deg if mn else 10.0
    defl = np.arange(-dmax, dmax + 1e-9, step_deg)
    if defl[-1] < dmax - 1e-9:
        defl = np.append(np.insert(defl, 0, -dmax), dmax)
    machs = cfg.flight_conditions.mach
    return generate_nose_increment_table(
        model, [min(machs), max(machs)], ang, ang, defl, defl, x_ref=cfg.mass.xcg_ref,
        carryover=carryover, carryover_x=carryover_x,
        source=f"UPROSZCZONA: smukle cialo + sam nos (alfa+delta), przenoszenie k={carryover:g}")


def placeholder_nose_table(cfg, step_deg: float = 2.0, max_angle_deg: float = 10.0) -> IncrementTable:
    """Zgodnosc wsteczna: metoda uproszczona z k = 0 (gorne ograniczenie)."""
    return screening_nose_table(cfg, carryover=0.0, step_deg=step_deg,
                                max_angle_deg=max_angle_deg)


def movable_nose_effector(table: IncrementTable, geom, cfg) -> IncrementTableEffector:
    """Efektor ruchomego nosa: kanaly (d_pitch, d_yaw), limit stozkowy z YAML."""
    mx = cfg.movable_nose.max_deflection_deg
    return IncrementTableEffector(
        table, geom.S_ref, geom.d_ref, channels=NOSE_CHANNELS,
        limits={"d_pitch": (-mx, mx), "d_yaw": (-mx, mx)},
        cone=("d_pitch", "d_yaw", mx), xcg_default=cfg.mass.xcg_ref, name="movable_nose")


def build_movable_nose_control(cfg, geom, commander, table: Optional[IncrementTable] = None):
    """
    ControlSystem dla control_type: movable_nose: commander (kanaly d_pitch,
    d_yaw) -> aktuator z sekcji actuator -> efektor tablicowy nosa.
    table None: plik z movable_nose.aero_table (domyslnie
    datcom_runs/<konfiguracja>/nose_increments.npz).
    """
    from .system import ControlSystem, build_actuator_from_config
    if getattr(cfg, "control_type", None) != "movable_nose" or cfg.movable_nose is None:
        raise ValueError("build_movable_nose_control: wymaga control_type: movable_nose")
    if table is None:
        path = resolve_table_path(cfg, getattr(cfg.movable_nose, "aero_table", None),
                                  "nose_increments.npz")
        if not path.exists():
            raise FileNotFoundError(
                f"Brak tablicy przyrostow nosa: {path}\n"
                f"Wypelnij IncrementTable wybrana metoda i zapisz (table.save(path)); do "
                f"etapu przesiewowego: screening_nose_table(cfg, carryover=k).save(path).")
        table = IncrementTable.load(path)
    act = build_actuator_from_config(getattr(cfg, "actuator", None), n_channels=2)
    return ControlSystem(commander, act, [movable_nose_effector(table, geom, cfg)])
