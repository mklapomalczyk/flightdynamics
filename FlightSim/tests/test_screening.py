"""
tests/test_screening.py
=======================
Etap przesiewowy i automatyczny wybor do CFD (control/screening.py).

  A) parameter_corners, metric_band (pasmo = min/max po narozach i nominale).
  B) select_for_cfd: regula 1 (metoda uproszczona / szerokie pasmo),
     regula 2 (najlepsza dopuszczalna DATCOM, opcjonalnie kontrast),
     regula 3 (przedzial naklada sie na lidera), regula 4 (konfiguracja
     bazowa), odrzucenie niedopuszczalnych (zapas statecznosci).
  C) guaranteed_pitch_authority: min po alfa i kierunkach, odwrocenie < 0.
  D) run_screening.py na danych z repozytorium (gdy sa pliki DATCOM).

Uruchomienie:  python3 tests/test_screening.py
"""

import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from control.screening import (ScreeningEntry, guaranteed_pitch_authority, metric_band,
                               parameter_corners, screen_low_fidelity, screen_point,
                               select_for_cfd)
from control.types import ControlWrench

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {extra}")


print("=" * 68)
print("TEST ETAPU PRZESIEWOWEGO (screening)")
print("=" * 68)

# ---------------------------------------------------------------------------
print("\nA. Pasmo niepewnosci")
c = parameter_corners({"a": (0, 1), "b": (2, 3), "c": (4, 5)})
check("3 parametry -> 8 naroznikow, wszystkie kombinacje",
      len(c) == 8 and {(d["a"], d["b"], d["c"]) for d in c} == {
          (a, b, cc) for a in (0, 1) for b in (2, 3) for cc in (4, 5)})
nom, lo, hi, corners = metric_band(lambda a, b: (a, b), lambda t: t[0] * 10 - t[1],
                                   {"a": (0.0, 1.0), "b": (0.0, 2.0)}, {"a": 0.5, "b": 1.0})
check("metric_band: nominal 4, lo -2, hi 10", (nom, lo, hi) == (4.0, -2.0, 10.0) and len(corners) == 4)
e = screen_low_fidelity("x", "nose", lambda k: k, lambda k: 1 + k, {"k": (0.0, 1.0)}, {"k": 0.5})
check("screen_low_fidelity: fidelity screening_low, pasmo 1..2, szerokosc wzgledna 2/3",
      e.fidelity == "screening_low" and (e.lo, e.hi) == (1.0, 2.0) and abs(e.rel_width - 2 / 3) < 1e-12)

# ---------------------------------------------------------------------------
print("\nB. Wybor do CFD")
E = [screen_point("tail", "tail", 9.0, static_margin=4.0),
     screen_point("wing", "wing", 9.6, static_margin=-0.9),
     screen_point("canards", "canards", 6.0, static_margin=1.2),
     screen_point("fins_small", "tail", 3.0, static_margin=3.0),
     screen_low_fidelity("nose", "movable_nose", lambda k: k, lambda k: 1 + 2 * k,
                         {"k": (0.0, 1.0)}, {"k": 0.5}),
     screen_low_fidelity("brakes", "aerobrakes", lambda k: k, lambda k: 0.2 + 0.4 * k,
                         {"k": (0.0, 1.0)}, {"k": 0.5})]
sel = select_for_cfd(E)
names = [s["name"] for s in sel]
rules = {s["name"]: s["rule"] for s in sel}
check("regula 1: metody uproszczone (nos, hamulce) zawsze do CFD",
      rules.get("nose") == "1" and rules.get("brakes") == "1")
check("regula 2: najlepsza DOPUSZCZALNA wg DATCOM (ogon, nie niestateczne skrzydla)",
      rules.get("tail") == "2" and "wing" not in names)
check("regula 4: konfiguracja bazowa jako kotwica walidacyjna",
      rules.get("rocket_70mm_baseline") == "4")
check("bez kontrastu i bez nakladania: canardy i maly ogon poza CFD",
      "canards" not in names and "fins_small" not in names)
sel2 = select_for_cfd(E, include_contrast=True, include_baseline=False)
check("kontrast: najslabsza dopuszczalna DATCOM dodana; bez bazowej",
      {s["name"]: s["rule"] for s in sel2}.get("fins_small") == "2"
      and "rocket_70mm_baseline" not in [s["name"] for s in sel2])
check("n_reference = 2: dwie najlepsze dopuszczalne DATCOM",
      [s["name"] for s in select_for_cfd(E, n_reference=2) if s["rule"] == "2"] == ["tail", "canards"])
E3 = E + [screen_low_fidelity("nose_big", "movable_nose", lambda k: k, lambda k: 7.0 + 4 * k,
                              {"k": (0.0, 1.0)}, {"k": 0.5})]
r3 = {s["name"]: s["rule"] for s in select_for_cfd(E3)}
check("regula 3: lider wg lo = ogon (9.0); nos_big (7..11) i canardy (6) — tylko przedzial "
      "nakladajacy sie na lidera wchodzi", r3.get("nose_big") == "1" and "canards" not in r3)
wide = [screen_point("tail", "tail", 9.0, static_margin=4.0),
        ScreeningEntry("cfd_wide", "tail", "screening_datcom", 5.0, 3.0, 9.5)]
r4 = {s["name"]: s["rule"] for s in select_for_cfd(wide, include_baseline=False)}
check("regula 1: szerokie pasmo (>25%) nawet dla DATCOM -> CFD", r4.get("cfd_wide") == "1")
r5 = {s["name"]: s["rule"] for s in select_for_cfd(
    [screen_point("a", "tail", 9.0, static_margin=4.0), screen_point("b", "tail", 8.9),
     screen_low_fidelity("n", "nose", lambda k: k, lambda k: 8.95 + k, {"k": (0.0, 0.2)},
                         {"k": 0.1})], include_baseline=False)}
check("regula 3: lider = metoda uproszczona (lo 8.95); DATCOM 'b' (8.9) nie siega lidera",
      r5.get("a") == "2" and "b" not in r5)
check("niedopuszczalne (zapas < 0.5 kal) oznaczone", not E[1].feasible and E[0].feasible
      and E[4].feasible)

# ---------------------------------------------------------------------------
print("\nC. Gwarantowany autorytet")


class FakeEffector:
    S_ref, d_ref = 1.0, 1.0

    def __init__(self, fn):
        self.fn = fn

    def wrench(self, u, fs):
        return ControlWrench(F=np.zeros(3), M=np.array([0.0, self.fn(u[0], np.degrees(fs.alpha)), 0.0]))


lin = FakeEffector(lambda d, a: 1e4 * 0.1 * d * (1.0 - 0.05 * a))
g = guaranteed_pitch_authority(lin, lambda d: [d], [10.0], alphas_deg=(0.0, 6.0))
check("liniowy, slabnacy z alfa: min po alfa = 0.1*10*(1-0.3) = 0.7", abs(g - 0.7) < 1e-12, f"({g})")
asym = FakeEffector(lambda d, a: 1e4 * (d if d > 0 else 0.3 * d))
check("niesymetryczny (slabszy kierunek -): miara = kierunek slabszy",
      abs(guaranteed_pitch_authority(asym, lambda d: [d], [1.0, 2.0], (0.0,)) - 0.6) < 1e-12)
rev = FakeEffector(lambda d, a: 1e4 * d * (1.0 - 0.2 * a))
check("odwrocenie sterowania przy alfa = 6 -> miara ujemna",
      guaranteed_pitch_authority(rev, lambda d: [d], [1.0], (0.0, 6.0)) < 0)

# ---------------------------------------------------------------------------
print("\nD. run_screening.py na danych z repozytorium")
if not (ROOT / "datcom_runs" / "rocket_70mm_tail_control" / "datcom_ctrl_d_pitch.out").exists():
    print("  [SKIP] brak plikow DATCOM sterowania")
else:
    out = subprocess.run([sys.executable, str(ROOT / "run_screening.py")], capture_output=True,
                         text=True, cwd=ROOT).stdout
    sel_block = out.split("Wybrane do CFD:")[1].split("Odrzucone")[0] if "Wybrane do CFD:" in out else ""
    check("nos i hamulce do CFD (regula 1)",
          "[1] rocket_70mm_movable_nose" in sel_block and "[1] rocket_70mm_aerobrakes" in sel_block)
    check("grupa kontrolna: sterowanie ogonem + konfiguracja bazowa",
          "[2] rocket_70mm_tail_control" in sel_block and "[4] rocket_70mm_baseline" in sel_block)
    check("canardy i skrzydla odrzucone (zapas statecznosci < 0.5 kal w obecnej geometrii)",
          "rocket_70mm_canards" in out.split("Odrzucone")[1]
          and "rocket_70mm_wing_control" in out.split("Odrzucone")[1] if "Odrzucone" in out else False)

print("\n" + "=" * 68)
print(f"  Wynik: {PASS}/{PASS + FAIL} testow zaliczonych")
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
