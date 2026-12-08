"""
tests/test_increment_table.py
=============================
Wspolny szkielet sterowania tablicowego (control/increment_table.py),
niezalezny od metody wyznaczenia tablicy.

  A) IncrementTable: wyszukanie w wezlach i interpolacja liniowa, przycinanie
     do siatki, brak osi -> KeyError, brakujace wspolczynniki = 0, walidacja.
  B) Plik .npz: zapis/odczyt bez strat, pickle (multiprocessing).
  C) IncrementTableEffector: konwencja znakow (CN, CY, CA, CM, CLN, CLL),
     kolejnosc kanalow, limity, stozek, subtract_zero, przeniesienie momentu
     do srodka masy, xcg_default, kontrola normalizacji i osi.
  D) resolve_table_path.

Uruchomienie:  python3 tests/test_increment_table.py
"""

import pickle
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from control.increment_table import (COEFF_KEYS, IncrementTable, IncrementTableEffector,
                                     PanelIncrementEffector, resolve_table_path, rot_x)
from control.types import FlightState

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {extra}")


def raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    return False


S, D = np.pi * 0.07 ** 2 / 4, 0.07
MACH = np.array([0.5, 1.0, 2.0])
ALPHA = np.array([-10.0, 0.0, 10.0])
DEL = np.array([-10.0, 0.0, 10.0, 20.0])
M_, A_, D_ = np.meshgrid(MACH, ALPHA, DEL, indexing="ij")
# Funkcja liniowa w kazdej osi -> interpolacja liniowa ma byc dokladna.
CN = 0.01 * D_ + 0.002 * A_ + 0.1 * M_ + 0.05
CM = -0.02 * D_


def table(**kw):
    args = dict(axes={"mach": MACH, "alpha": ALPHA, "d": DEL},
                coeffs={"CN": CN, "CM": CM}, S_ref=S, d_ref=D, x_ref=0.5, source="test")
    args.update(kw)
    return IncrementTable(**args)


print("=" * 68)
print("TEST SZKIELETU TABLICY PRZYROSTOW (increment_table)")
print("=" * 68)

# ---------------------------------------------------------------------------
print("\nA. IncrementTable")
T = table()
c = T.lookup({"mach": 1.0, "alpha": 0.0, "d": 10.0})
check("wezel siatki: dokladna wartosc", abs(c["CN"] - (0.1 + 0.1 + 0.05)) < 1e-12)
c = T.lookup({"mach": 1.5, "alpha": 5.0, "d": 5.0, "beta": 3.0})
check("miedzy wezlami: interpolacja liniowa (dodatkowe klucze ignorowane)",
      abs(c["CN"] - (0.05 + 0.01 + 0.15 + 0.05)) < 1e-12)
check("brakujace wspolczynniki = 0, komplet kluczy",
      set(c) == set(COEFF_KEYS) and c["CA"] == 0.0 and c["CLL"] == 0.0)
c = T.lookup({"mach": 5.0, "alpha": -40.0, "d": 30.0})
check("poza siatka: przyciecie do brzegu (bez ekstrapolacji)",
      abs(c["CN"] - (0.2 - 0.02 + 0.2 + 0.05)) < 1e-12)
check("brak wartosci osi -> KeyError", raises(KeyError, lambda: T.lookup({"mach": 1.0, "d": 0.0})))
check("walidacja: os nierosnaca -> ValueError",
      raises(ValueError, lambda: table(axes={"mach": MACH[::-1], "alpha": ALPHA, "d": DEL})))
check("walidacja: os z 1 punktem -> ValueError",
      raises(ValueError, lambda: table(axes={"mach": [1.0], "alpha": ALPHA, "d": DEL},
                                       coeffs={"CN": CN[:1]})))
check("walidacja: ksztalt != siatka -> ValueError",
      raises(ValueError, lambda: table(coeffs={"CN": CN[:, :, :2]})))
check("walidacja: nieznany wspolczynnik -> ValueError",
      raises(ValueError, lambda: table(coeffs={"CX": CN})))
check("walidacja: S_ref <= 0 -> ValueError", raises(ValueError, lambda: table(S_ref=0.0)))

# ---------------------------------------------------------------------------
print("\nB. Plik .npz i pickle")
p = T.save(Path(tempfile.mkdtemp()) / "sub" / "t.npz")
T2 = IncrementTable.load(p)
pt = {"mach": 1.3, "alpha": 3.0, "d": 7.0}
check("zapis/odczyt: osie, wspolczynniki, normalizacja, x_ref, source",
      T2.axis_names == T.axis_names and np.array_equal(T2.coeffs["CM"], CM)
      and (T2.S_ref, T2.d_ref, T2.x_ref, T2.source) == (T.S_ref, T.d_ref, T.x_ref, T.source)
      and T2.lookup(pt) == T.lookup(pt))
Tf = table(fidelity="cfd", params={"k": 0.5})
Tf2 = IncrementTable.load(Tf.save(Path(tempfile.mkdtemp()) / "f.npz"))
check("fidelity i params zapisywane w pliku; domyslnie 'unspecified'",
      Tf2.fidelity == "cfd" and Tf2.params == {"k": 0.5} and T2.fidelity == "unspecified")
check("nieznany poziom wiarygodnosci -> ValueError", raises(ValueError, lambda: table(fidelity="good")))
T3 = pickle.loads(pickle.dumps(T))
check("pickle (multiprocessing): interpolatory odbudowane", T3.lookup(pt) == T.lookup(pt))

# ---------------------------------------------------------------------------
print("\nC. IncrementTableEffector")


def fs(a=0.0, b=0.0, xcg=0.5, q=1.0e4, mach=1.0):
    return FlightState(t=0.0, alpha=np.radians(a), beta=np.radians(b), mach=mach,
                       q_dyn=q, speed=300.0, xcg=xcg)


qS, qSd = 1.0e4 * S, 1.0e4 * S * D
grid = {"mach": MACH, "d": DEL}
ones = np.ones((3, 4))
for key, fn in [("CN", lambda w: w.F[2] == -qS), ("CY", lambda w: w.F[1] == qS),
                ("CA", lambda w: w.F[0] == -qS), ("CM", lambda w: w.M[1] == qSd),
                ("CLN", lambda w: w.M[2] == qSd), ("CLL", lambda w: w.M[0] == qSd)]:
    Ek = IncrementTableEffector(IncrementTable(grid, {key: ones}, S, D, x_ref=0.5), S, D,
                                channels=("d",), subtract_zero=False)
    w = Ek.wrench(np.array([5.0]), fs())
    n_nonzero = int(np.count_nonzero(np.abs(np.r_[w.F, w.M]) > 1e-9))
    check(f"konwencja {key} = 1 (x_ref = xcg): jedna skladowa o znaku DATCOM", fn(w) and n_nonzero == 1)

E = IncrementTableEffector(T, S, D, channels=("x", "d"), limits={"d": (-5.0, 15.0)})
w = E.wrench(np.array([3.0, 10.0]), fs())
dcn = 0.01 * 10.0
check("kolejnosc kanalow: u[1] -> 'd'; kanal spoza tablicy tylko logowany",
      abs(w.F[2] + dcn * qS) < 1e-9 and w.diag["d_act"] == 10.0 and w.diag["x_act"] == 3.0)
check("limit kanalu: 25 -> 15, -9 -> -5",
      E.commands(np.array([0.0, 25.0]))["d"] == 15.0 and E.commands(np.array([0.0, -9.0]))["d"] == -5.0)
check("subtract_zero: d = 0 -> dokladnie zero (mimo CN(0) != 0 w tablicy)",
      np.allclose(E.wrench(np.array([0.0, 0.0]), fs(a=4.0)).F, 0.0))
Eraw = IncrementTableEffector(T, S, D, channels=("d",), subtract_zero=False)
check("subtract_zero=False: surowa wartosc tablicy przy d = 0",
      abs(Eraw.wrench(np.array([0.0]), fs()).F[2] + (0.1 + 0.05) * qS) < 1e-9)
w1 = E.wrench(np.array([0.0, 10.0]), fs(xcg=0.8))
check("przeniesienie momentu do xcg: dMy = (xcg - x_ref) * (-Fz)",
      abs((w1.M[1] - w.M[1]) - 0.3 * (-w.F[2])) < 1e-9)
w0 = E.wrench(np.array([0.0, 10.0]), fs(xcg=0.0))
Ed = IncrementTableEffector(T, S, D, channels=("x", "d"), xcg_default=0.8)
check("fs.xcg = 0 -> xcg_default",
      abs(Ed.wrench(np.array([0.0, 10.0]), fs(xcg=0.0)).M[1] - w1.M[1]) < 1e-9
      and abs(w0.M[1] - (w.M[1] - 0.5 * (-w.F[2]))) < 1e-9)
Ec = IncrementTableEffector(T, S, D, channels=("d", "e"), cone=("d", "e", 10.0),
                            limits={"d": (-8.0, 8.0)})
cc = Ec.commands(np.array([12.0, 9.0]))
check("stozek przed limitem osi: (12, 9) -> (8, 6)", abs(cc["d"] - 8.0) < 1e-12 and abs(cc["e"] - 6.0) < 1e-12)
check("q_dyn = 0 -> zerowy wrench, diag z komenda",
      np.allclose(E.wrench(np.array([0.0, 10.0]), fs(q=0.0)).F, 0.0))
check("os tablicy, ktora nie jest stanem ani kanalem -> ValueError",
      raises(ValueError, lambda: IncrementTableEffector(T, S, D, channels=("x",))))
check("inna normalizacja (d_ref 1.285) -> ValueError",
      raises(ValueError, lambda: IncrementTableEffector(T, S, 1.285, channels=("d",))))

# ---------------------------------------------------------------------------
print("\nC2. PanelIncrementEffector (N paneli z tablicy jednego panelu)")
check("rot_x(90): panel gorny (0,0,-1) -> prawy (0,1,0)",
      np.allclose(rot_x(np.radians(90.0)) @ np.array([0.0, 0.0, -1.0]), [0.0, 1.0, 0.0]))
PA = {"alpha": ALPHA, "b": np.array([0.0, 90.0])}
bb = np.array([0.0, 1.0])
# Panel referencyjny (na gorze): opor CA i "sila do gory" CN ~ alfa (tylko gdy wysuniety).
TP = IncrementTable(PA, {"CA": np.outer(np.ones(3), bb), "CN": np.outer(0.01 * ALPHA, bb),
                         "CM": np.outer(np.ones(3), bb)}, S, D, x_ref=0.5)
EP = PanelIncrementEffector(TP, S, D, [0, 90, 180, 270], channels=("p", "y", "b"),
                            mixer=[[1, 0, 1], [0, 1, 1], [-1, 0, 1], [0, -1, 1]],
                            panel_limits=(0.0, 90.0), panel_axis="b")
w = EP.wrench(np.array([0.0, 0.0, 90.0]), fs())
check("4 panele symetrycznie: CA sumuje sie, CM paneli znosi sie", abs(w.F[0] + 4 * qS) < 1e-9
      and np.allclose(w.M, 0.0, atol=1e-9))
w = EP.wrench(np.array([90.0, 0.0, 0.0]), fs())
check("mikser: p = 90 -> tylko panel gorny (CM panelu -> +My)",
      np.allclose(EP.panel_deflections(np.array([90.0, 0.0, 0.0])), [90, 0, 0, 0])
      and abs(w.M[1] - qSd) < 1e-9 and abs(w.F[0] + qS) < 1e-9)
w = EP.wrench(np.array([0.0, 90.0, 0.0]), fs())
check("panel prawy (PHI 90): CM panelu -> +Mz", abs(w.M[2] - qSd) < 1e-9 and abs(w.M[1]) < 1e-9)
wt = EP.wrench(np.array([90.0, 0.0, 0.0]), fs(a=10.0))
wr = EP.wrench(np.array([0.0, 90.0, 0.0]), fs(b=-10.0))
# Os Z ukladu panelu ("do osi rakiety") dla panelu prawego to -Y ciala.
check("panel prawy przy beta=-10 widzi to samo co gorny przy alfa=10 (Fz_gorny = -Fy_prawy)",
      abs(wt.F[2] + wr.F[1]) < 1e-9 and abs(wt.F[2]) > 0)
check("tablica panelu bez osi panelu -> ValueError",
      raises(ValueError, lambda: PanelIncrementEffector(TP, S, D, [0], ("x",), [[1]], (0, 90),
                                                        panel_axis="brake")))

# ---------------------------------------------------------------------------
print("\nD. resolve_table_path")
cfg = SimpleNamespace(name="rocket_x")
check("domyslnie datcom_runs/<konfiguracja>/<plik>",
      resolve_table_path(cfg, None, "a.npz") == ROOT / "datcom_runs" / "rocket_x" / "a.npz")
check("sciezka wzgledna wzgledem FlightSim, bezwzgledna bez zmian",
      resolve_table_path(cfg, "x/b.npz", "a.npz") == ROOT / "x" / "b.npz"
      and resolve_table_path(cfg, "/tmp/c.npz", "a.npz") == Path("/tmp/c.npz"))

print("\n" + "=" * 68)
print(f"  Wynik: {PASS}/{PASS + FAIL} testow zaliczonych")
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
