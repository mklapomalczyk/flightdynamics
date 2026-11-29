"""
tests/test_tail_wing_control.py
================================
Tier 1 rozbudowy sterowania: tail control (ster ogonowy, ZA xcg) i wing
control (skrzydla ~przy xcg) przez ten sam efektor co canardy. Roznica to
POLOZENIE zestawu i wynikajacy z niego ZNAK momentu.

Czesci (wszystkie bez uruchamiania DATCOM):

  A) Niezmiennik znaku expected_pitch_sign — geometryczny: +1 przed xcg
     (canard), -1 za xcg (ogon), 0 na xcg.
  B) Konfiguracje tail/wing laduja sie, maja wlasciwy control_type i polozenie
     wzgledem xcg; walidacja odrzuca brak control_surfaces.
  C) Generacja decka DATCOM: zestaw sterowy trafia na wlasciwy $FINSET
     (nos->ogon) z karta DELTA.
  D) AeroSurfaceEffector wiernie mapuje pochodne C*_delta na momenty, a
     zbudowana tablica OGONOWA (Cm_delta przeciwny do CN_delta) spelnia
     uogolniony niezmiennik znaku.

Uruchomienie:  python3 tests/test_tail_wing_control.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from control.derivatives import ControlDerivTable, expected_pitch_sign
from control.effectors import AeroSurfaceEffector
from control.types import FlightState
from datcom_io.config_reader import load_config, AERO_SURFACE_CONTROL_TYPES
from datcom_io.missile_datcom_generator import (generate_missile_datcom_input,
                                               _effective_fin_sets)

PASS = FAIL = SKIP = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {extra}")


print("=" * 68)
print("TEST STEROWANIA OGONOWEGO I SKRZYDLAMI (tail / wing control)")
print("=" * 68)

# ---------------------------------------------------------------------------
# A) Niezmiennik znaku — geometria
# ---------------------------------------------------------------------------
print("\nA. Niezmiennik znaku expected_pitch_sign(x_surface, xcg)")
XCG = 0.71
check("canard (przed xcg) -> +1", expected_pitch_sign(0.15, XCG) == +1.0)
check("ogon (za xcg) -> -1",      expected_pitch_sign(1.16, XCG) == -1.0)
check("na xcg -> 0 (brak ramienia pitch)", expected_pitch_sign(XCG, XCG) == 0.0)

# ---------------------------------------------------------------------------
# B) Konfiguracje
# ---------------------------------------------------------------------------
print("\nB. Konfiguracje tail/wing")
cfg_tail = load_config(str(ROOT / "configurations" / "rocket_70mm_tail_control.yaml"))
cfg_wing = load_config(str(ROOT / "configurations" / "rocket_70mm_wing_control.yaml"))

check("tail: control_type == 'tail'", cfg_tail.control_type == "tail")
check("wing: control_type == 'wing'", cfg_wing.control_type == "wing")
check("'tail' i 'wing' sa typami powierzchniowymi",
      "tail" in AERO_SURFACE_CONTROL_TYPES and "wing" in AERO_SURFACE_CONTROL_TYPES)

cs_tail = cfg_tail.control_surfaces[0]
cs_wing = cfg_wing.control_surfaces[0]
xcg_t = cfg_tail.mass.xcg_ref
check("tail: powierzchnia sterowa ZA xcg",
      cs_tail.position > xcg_t, f"(x={cs_tail.position}, xcg={xcg_t})")
check("wing: pasywny ogon obecny (statecznosc)",
      any(f.name == "main_fins" for f in cfg_wing.fins))

# walidacja: typ powierzchniowy bez control_surfaces -> blad
bad_yaml = (
    "name: bad\ncontrol_type: tail\n"
    "flight_conditions:\n  mach: [0.5]\n  alpha: [0.0]\n  altitude: 1000.0\n"
    "body:\n  length: 1.285\n  diameter: 0.070\n  nose:\n    type: ogive\n    length: 0.225\n"
    "fins: []\n"
    "mass:\n  xcg_ref: 0.71\n"
)
tmp = Path(tempfile.gettempdir()) / "bad_tail.yaml"
tmp.write_text(bad_yaml)
raised = False
try:
    load_config(str(tmp))
except ValueError:
    raised = True
check("walidacja: control_type tail bez control_surfaces -> ValueError", raised)

# ---------------------------------------------------------------------------
# C) Generacja decka DATCOM
# ---------------------------------------------------------------------------
print("\nC. Generacja decka DATCOM — zestaw sterowy na wlasciwym $FINSET")


def deck_finsets(cfg, name):
    sets, ctrl_idx = _effective_fin_sets(cfg, include_controls=True)
    out = Path(tempfile.gettempdir()) / f"{name}.inp"
    generate_missile_datcom_input(cfg, out, mach_list=[0.5], alpha_list=[0.0, 2.0])
    txt = out.read_text()
    return sets, ctrl_idx, txt


sets_t, idx_t, txt_t = deck_finsets(cfg_tail, "deck_tail")
check("tail: jeden zestaw, sterowy", len(sets_t) == 1 and idx_t == [1])
check("tail: $FINSET1 na pozycji ogona (XLE=1.16)", "$FINSET1 XLE=1.1600" in txt_t)
check("tail: karta DELTA1 obecna", "DELTA1=" in txt_t)

sets_w, idx_w, txt_w = deck_finsets(cfg_wing, "deck_wing")
# nos->ogon: wings (0.62) = FINSET1 (sterowy), main_fins (1.16) = FINSET2 (pasywny)
check("wing: dwa zestawy, sterowy pierwszy", len(sets_w) == 2 and idx_w == [1])
check("wing: $FINSET1 skrzydla (XLE=0.62)", "$FINSET1 XLE=0.6200" in txt_w)
check("wing: $FINSET2 ogon pasywny (XLE=1.16)", "$FINSET2 XLE=1.1600" in txt_w)
check("wing: karta DELTA1 (sterowa) obecna", "DELTA1=" in txt_w)

# ---------------------------------------------------------------------------
# D) Efektor + uogolniony niezmiennik znaku na zbudowanej tablicy
# ---------------------------------------------------------------------------
print("\nD. AeroSurfaceEffector: wierne mapowanie + znak dla zestawu ogonowego")

alpha = np.deg2rad(np.array([-10., 0., 10.]))
mach = np.array([0.3, 0.8, 1.2])
ones = np.ones((len(alpha), len(mach)))


def const_table(cm, cn, cl=0.0, cy=0.0):
    return ControlDerivTable(
        alpha_rad=alpha, mach=mach,
        Cm_delta=cm * ones, Cn_delta=0.0 * ones, Cl_delta=cl * ones,
        CN_delta=cn * ones, CY_delta=cy * ones,
        xcg_ref=0.71, S_ref=np.pi * 0.07**2 / 4, d_ref=0.070)


S_ref = np.pi * 0.07**2 / 4
d_ref = 0.070
fs = FlightState(t=0.0, alpha=0.0, mach=0.8, q_dyn=1.0e4, speed=270.0)

# Zestaw OGONOWY: fizycznie CN_delta > 0, a moment STABILIZUJACY (nos w dol)
# => Cm_delta < 0. Czyli sign(Cm_delta) = -sign(CN_delta), zgodnie z
# expected_pitch_sign(1.16, 0.71) = -1.
tail_tab = const_table(cm=-0.5, cn=+2.0)
eff_tail = AeroSurfaceEffector(tail_tab, S_ref=S_ref, d_ref=d_ref, name="tail")
w = eff_tail.wrench(np.array([+5.0, 0.0, 0.0]), fs)   # +5 deg pitch
my_expected = -0.5 * np.deg2rad(5.0) * fs.q_dyn * S_ref * d_ref
check("efektor: My = Cm_delta*delta*q*S*d (wierne mapowanie)",
      abs(w.My - my_expected) < 1e-9, f"(My={w.My:.4f} vs {my_expected:.4f})")
check("ogon: +d_pitch -> My < 0 (moment stabilizujacy, nos w dol)", w.My < 0.0)

s_exp_tail = expected_pitch_sign(1.16, 0.71)
check("ogon: uogolniony niezmiennik sign(Cm)=sign(CN)*s spelniony",
      np.sign(-0.5) == np.sign(+2.0) * s_exp_tail)

# Dla porownania: canard (przed xcg) ma sign(Cm_delta)=+sign(CN_delta).
s_exp_canard = expected_pitch_sign(0.15, 0.71)
check("canard: niezmiennik z przeciwnym znakiem momentu",
      np.sign(+0.5) == np.sign(+2.0) * s_exp_canard)

# brak cisnienia dynamicznego -> brak momentu sterowania
w0 = eff_tail.wrench(np.array([+5.0, 0.0, 0.0]),
                     FlightState(t=0.0, mach=0.0, q_dyn=0.0, speed=0.0))
check("brak q_dyn -> zerowy wrench sterowania", abs(w0.My) < 1e-12)

# ---------------------------------------------------------------------------
print("\n" + "=" * 68)
total = PASS + FAIL
print(f"  Wynik: {PASS}/{total} testow zaliczonych" + (f", {SKIP} pominietych" if SKIP else ""))
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
