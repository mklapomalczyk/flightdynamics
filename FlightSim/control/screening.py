"""
control/screening.py
====================
Etap PRZESIEWOWY metodyki: metody tanie (DATCOM, metody uproszczone) daja
miare skutecznosci sterowania dla kazdej konfiguracji, a ten modul
AUTOMATYCZNIE wybiera konfiguracje do pogłębionej analizy CFD.

Pasmo niepewnosci (metric_band)
-------------------------------
Metoda uproszczona ma parametry niepewnosci (np. NOSE_PARAM_RANGES,
AEROBRAKE_PARAM_RANGES). Miare liczymy dla wartosci nominalnych i we
wszystkich narozach zakresow parametrow -> przedzial [lo, hi]. Dla DATCOM
(w zakresie waznosci) przedzial jest punktowy.

Regula wyboru do CFD (select_for_cfd)
-------------------------------------
  1. fidelity = screening_low albo wzgledna szerokosc pasma > prog
     -> CFD ("metoda uproszczona / szerokie pasmo niepewnosci");
  2. grupa kontrolna z konfiguracji, dla ktorych DATCOM jest wiarygodny:
     n_reference najlepszych wg miary ("najlepsza wg DATCOM") — CFD
     weryfikuje wynik, na ktorym opiera sie wniosek, i mierzy blad
     przesiewu tam, gdzie DATCOM powinien dzialac;
     opcjonalnie najslabsza ("kontrast" — czy CFD zachowuje kolejnosc);
  3. konfiguracje DATCOM, ktorych przedzial naklada sie na przedzial lidera
     (najwieksze lo) -> CFD ("konkuruje o pierwsze miejsce");
  4. opcjonalnie konfiguracja bazowa (pasywna) — kotwica walidacyjna
     lot -> DATCOM -> CFD (dane z lotow).
Konfiguracje NIEDOPUSZCZALNE (feasible = False, np. zapas statecznosci
statycznej ponizej progu) nie wchodza do grupy kontrolnej ani do reguly 3 —
sa raportowane jako odrzucone (do przeprojektowania, nie do CFD).

Miara autorytetu (guaranteed_pitch_authority)
---------------------------------------------
GWARANTOWANY autorytet w pochyleniu: dla kazdego alfa z listy i obu
kierunkow komendy bierzemy najlepsze dostepne wychylenie (max po
wychyleniach |dCm| we wlasciwym kierunku), a miara to MINIMUM po alfa i
kierunkach. Ujemna wartosc = odwrocenie sterowania. Dla hamulcow
uwzglednia, ze przy alfa > 0 panel gorny jest po stronie zawietrznej.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .types import FlightState

LOW_FIDELITY = ("screening_low",)


@dataclass
class ScreeningEntry:
    name:     str
    control_type: str
    fidelity: str
    value:    float                     # wartosc nominalna miary
    lo:       float
    hi:       float
    corners:  List[Tuple[Dict[str, float], float]] = field(default_factory=list)
    note:     str = ""
    feasible: bool = True
    static_margin: Optional[float] = None     # [kalibry]

    @property
    def rel_width(self) -> float:
        return (self.hi - self.lo) / max(abs(self.value), 1e-12)


def parameter_corners(ranges: Dict[str, Tuple[float, float]]) -> List[Dict[str, float]]:
    """Wszystkie narozniki prostopadloscianu parametrow (2^n kombinacji)."""
    names = list(ranges)
    return [dict(zip(names, combo)) for combo in itertools.product(*(ranges[n] for n in names))]


def metric_band(make_table: Callable[..., object], metric: Callable[[object], float],
                ranges: Dict[str, Tuple[float, float]], nominal: Dict[str, float]):
    """(nominal, lo, hi, [(parametry, miara)...]) — miara w narozach zakresow."""
    nom = float(metric(make_table(**nominal)))
    corners = [(p, float(metric(make_table(**p)))) for p in parameter_corners(ranges)]
    vals = [nom] + [v for _, v in corners]
    return nom, min(vals), max(vals), corners


def screen_low_fidelity(name: str, control_type: str, make_table, metric, ranges, nominal,
                        note: str = "", static_margin: Optional[float] = None,
                        min_static_margin: float = 0.5) -> ScreeningEntry:
    nom, lo, hi, corners = metric_band(make_table, metric, ranges, nominal)
    return ScreeningEntry(name, control_type, "screening_low", nom, lo, hi, corners, note,
                          feasible=_feasible(static_margin, min_static_margin),
                          static_margin=static_margin)


def screen_point(name: str, control_type: str, value: float,
                 fidelity: str = "screening_datcom", note: str = "",
                 static_margin: Optional[float] = None,
                 min_static_margin: float = 0.5) -> ScreeningEntry:
    return ScreeningEntry(name, control_type, fidelity, float(value), float(value),
                          float(value), [], note,
                          feasible=_feasible(static_margin, min_static_margin),
                          static_margin=static_margin)


def _feasible(sm: Optional[float], min_sm: float) -> bool:
    return True if sm is None else bool(sm >= min_sm)


def select_for_cfd(entries: Sequence[ScreeningEntry], n_reference: int = 1,
                   include_contrast: bool = False, include_baseline: bool = True,
                   rel_width_threshold: float = 0.25,
                   baseline_name: str = "rocket_70mm_baseline") -> List[Dict[str, str]]:
    """Lista {name, reason, rule} — konfiguracje do CFD z uzasadnieniem."""
    sel: List[Dict[str, str]] = []
    chosen = set()

    def add(e_name, reason, rule):
        if e_name not in chosen:
            chosen.add(e_name)
            sel.append({"name": e_name, "reason": reason, "rule": rule})

    for e in entries:
        if e.fidelity in LOW_FIDELITY:
            add(e.name, f"metoda uproszczona (pasmo {e.lo:.4g}..{e.hi:.4g})", "1")
        elif e.rel_width > rel_width_threshold:
            add(e.name, f"szerokie pasmo niepewnosci ({100 * e.rel_width:.0f}%)", "1")

    credible = sorted([e for e in entries if e.name not in chosen and e.feasible],
                      key=lambda e: e.value, reverse=True)
    for e in credible[:max(0, n_reference)]:
        add(e.name, f"grupa kontrolna: najlepsza wg DATCOM ({e.value:.4g})", "2")
    if include_contrast and len(credible) > n_reference:
        e = credible[-1]
        add(e.name, f"grupa kontrolna: kontrast — najslabsza wg DATCOM ({e.value:.4g})", "2")

    feasible = [e for e in entries if e.feasible]
    if feasible:
        leader = max(feasible, key=lambda e: e.lo)
        for e in credible:
            if e.hi >= leader.lo and e.name != leader.name:
                add(e.name, f"przedzial naklada sie na lidera {leader.name} "
                            f"(lo={leader.lo:.4g})", "3")
        if leader.name not in chosen:
            add(leader.name, "lider przesiewu", "3")

    if include_baseline:
        add(baseline_name, "kotwica walidacyjna: dane z lotow + DATCOM (pasywna)", "4")
    return sel


# ---------------------------------------------------------------------------
def guaranteed_pitch_authority(effector, command, deflections: Sequence[float],
                               alphas_deg: Sequence[float] = (0.0, 6.0), mach: float = 0.8,
                               xcg: float = 0.0) -> float:
    """
    min po alfa i kierunku (+/-) z max po wychyleniu (kierunek * dCm).
    command(d) -> wektor u dla wychylenia d w kanale pitch (d moze byc ujemne).
    """
    vals = []
    for a in alphas_deg:
        for sgn in (1.0, -1.0):
            vals.append(max(sgn * pitch_moment_coeff(effector, command(sgn * d), mach, a, xcg)
                            for d in deflections))
    return float(min(vals))


def pitch_moment_coeff(effector, u, mach: float = 0.8, alpha_deg: float = 0.0,
                       xcg: float = 0.0, q_dyn: float = 1.0e4) -> float:
    """dCm = M_y / (q S d) wzgledem xcg dla komendy u (miara autorytetu pitch)."""
    fs = FlightState(t=0.0, alpha=np.radians(alpha_deg), beta=0.0, mach=mach,
                     q_dyn=q_dyn, speed=270.0, xcg=xcg)
    w = effector.wrench(np.asarray(u, float), fs)
    return float(w.M[1] / (q_dyn * effector.S_ref * effector.d_ref))


def format_selection(entries: Sequence[ScreeningEntry], selection: Sequence[Dict[str, str]],
                     metric_name: str = "dCm_max") -> str:
    lines = [f"{'konfiguracja':28s} {'typ':13s} {'wiarygodnosc':17s} "
             f"{metric_name + ' nom':>12s} {'lo':>8s} {'hi':>8s} {'SM[kal]':>8s}"]
    for e in sorted(entries, key=lambda e: e.value, reverse=True):
        sm = f"{e.static_margin:8.2f}" if e.static_margin is not None else f"{'-':>8s}"
        lines.append(f"{e.name:28s} {e.control_type:13s} {e.fidelity:17s} "
                     f"{e.value:12.4f} {e.lo:8.4f} {e.hi:8.4f} {sm}")
    lines.append("")
    lines.append("Wybrane do CFD:")
    for s in selection:
        lines.append(f"  [{s['rule']}] {s['name']:28s} — {s['reason']}")
    rejected = [e for e in entries if not e.feasible]
    if rejected:
        lines.append("")
        lines.append("Odrzucone (niedopuszczalne — do przeprojektowania, nie do CFD):")
        for e in rejected:
            lines.append(f"      {e.name:28s} — zapas statecznosci {e.static_margin:.2f} kal")
    return "\n".join(lines)
