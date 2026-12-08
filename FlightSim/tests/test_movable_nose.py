"""
tests/test_movable_nose.py
===========================
Ruchomy nos (control_type: movable_nose) — przegub dwuosiowy na podstawie nosa.

  A) Konfiguracja i walidacja (przegub tylko na podstawie nosa, sekcja
     wymagana, siatka alfa >= 0 i <= 20 wartosci).
  B) Deck DATCOM samego nosa: $AXIBOD tylko nos (bez LCENTR/LAFT i bez DEXIT
     = bez oporu dennego), XCG = przegub, alfa >= 0, bez pletw.
  C) Szkielet tablicowy: IncrementTable wygenerowana z modelu "sam nos" na
     tablicy z teorii smuklego ciala (bez DATCOM) + IncrementTableEffector:
     zero przy delta=0, znaki (+d_pitch -> nos w gore, +d_yaw -> nos w prawo),
     symetria pitch/yaw, liniowosc dla malych wychylen (CN_alfa ~ 2/rad),
     ramie momentu = (xcg - przegub) + (przegub - CP nosa), zgodnosc z
     generatorem w wezle siatki (alfa+delta), limit stozkowy, przeniesienie
     momentu do srodka masy; tablica zastepcza i ladowanie z pliku .npz.
  C2) Metoda uproszczona z przenoszeniem sily na kadlub (carryover k):
     k = 0 — gorne ograniczenie (sam nos), k = 1 — teoria smuklego ciala
     (sila netto 0, czysta para niezalezna od xcg), k = 0.5 — pomiedzy.
  D) W modelu 6DOF: skok d_pitch daje dodatnie q (nos w gore), d_yaw dodatnie r.
  E) Gdy jest datcom_nose.out: fizyczna spojnosc tablicy z DATCOM.

Uruchomienie:  python3 tests/test_movable_nose.py
"""

import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from types import SimpleNamespace

from control.increment_table import IncrementTable
from control.movable_nose import (NoseAloneLoadModel, build_movable_nose_control,
                                  build_nose_table, generate_nose_increment_table,
                                  movable_nose_effector, placeholder_nose_table,
                                  screening_nose_table, slender_body_nose_table)
from control.types import FlightState
from datcom_io.config_reader import load_config
from datcom_io.missile_datcom_generator import generate_nose_alone_input

PASS = FAIL = SKIP = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {extra}")


CFG = ROOT / "configurations" / "rocket_70mm_movable_nose.yaml"
TMP = Path(tempfile.gettempdir())
S_REF, D_REF = np.pi * 0.070 ** 2 / 4, 0.070


def raises(text):
    p = TMP / "nose_bad.yaml"
    p.write_text(text)
    try:
        with redirect_stdout(io.StringIO()):
            load_config(str(p))
    except ValueError:
        return True
    return False


print("=" * 68)
print("TEST RUCHOMEGO NOSA (movable_nose)")
print("=" * 68)

# ---------------------------------------------------------------------------
print("\nA. Konfiguracja")
cfg = load_config(str(CFG))
mn = cfg.movable_nose
check("control_type == movable_nose, przegub na podstawie nosa, limit 10 deg",
      cfg.control_type == "movable_nose" and abs(mn.hinge_x - cfg.body.nose.length) < 1e-9
      and mn.max_deflection_deg == 10.0)
src = CFG.read_text()
check("walidacja: przegub poza podstawa nosa -> ValueError",
      raises(src.replace("hinge_x:            0.225", "hinge_x:            0.150", 1)))
check("walidacja: brak sekcji movable_nose -> ValueError",
      raises(src.replace("movable_nose:\n", "movable_nose_x:\n", 1)))
check("walidacja: ujemne alfa w sweepie -> ValueError",
      raises(src.replace("alpha_sweep_deg: [0.0,", "alpha_sweep_deg: [-2.0,", 1)))

# ---------------------------------------------------------------------------
print("\nB. Deck DATCOM samego nosa")
out = TMP / "nose_deck.dat"
with redirect_stdout(io.StringIO()):
    generate_nose_alone_input(cfg, out)
deck = out.read_text()
check("$AXIBOD tylko nos: LNOSE = przegub, bez LCENTR/LAFT/DAFT",
      "LNOSE=0.2250" in deck and "LCENTR" not in deck and "LAFT" not in deck and "DAFT" not in deck)
check("bez DEXIT (podstawa nosa nie jest dnem -> brak oporu dennego)", "DEXIT" not in deck)
check("moment wzgledem przegubu: $REFQ XCG = 0.225, LREF = srednica",
      "XCG=0.2250" in deck and "LREF=0.0700" in deck)
check("bez pletw, alfa >= 0 (12 wartosci do 24 deg)",
      "$FINSET" not in deck and "NALPHA=12." in deck and "ALPHA=0.0," in deck and "24.0,$" in deck)

# ---------------------------------------------------------------------------
print("\nC. Szkielet tablicowy (IncrementTable + IncrementTableEffector)")
check("sekcja movable_nose: aero_table domyslnie None (plik domyslny)", mn.aero_table is None)
NT = slender_body_nose_table(0.225, D_REF, ca=0.1)
LM = NoseAloneLoadModel(NT, S_ref=S_REF, d_ref=D_REF)
_ang = np.arange(-6.0, 6.0 + 1e-9, 2.0)
_dfl = np.arange(-10.0, 10.0 + 1e-9, 1.0)
T = generate_nose_increment_table(LM, [0.5, 1.0], _ang, _ang, _dfl, _dfl, x_ref=0.71,
                                  source="test: smukle cialo")
GEOMT = SimpleNamespace(S_ref=S_REF, d_ref=D_REF)
E = movable_nose_effector(T, GEOMT, cfg)
check("tablica nosa: osie (mach, alpha, beta, d_pitch, d_yaw), x_ref = 0.71",
      T.axis_names == ("mach", "alpha", "beta", "d_pitch", "d_yaw") and T.x_ref == 0.71)


def fs(a=0.0, b=0.0, xcg=0.71, q=1.0e4):
    return FlightState(t=0.0, alpha=np.radians(a), beta=np.radians(b), mach=0.8,
                       q_dyn=q, speed=270.0, xcg=xcg)


qS = 1.0e4 * S_REF
w0 = E.wrench(np.array([0.0, 0.0]), fs(a=3.0, b=-2.0))
check("delta = 0 -> zerowy przyrost (nos w pasywnej aero), tez poza wezlami siatki",
      np.allclose(w0.F, 0) and np.allclose(w0.M, 0))
wp = E.wrench(np.array([5.0, 0.0]), fs())
wy = E.wrench(np.array([0.0, 5.0]), fs())
check("+d_pitch: sila do gory (Fz<0), nos w gore (My>0), bez yaw/roll",
      wp.F[2] < 0 and wp.M[1] > 0 and abs(wp.F[1]) < 1e-9 and abs(wp.M[2]) < 1e-9
      and abs(wp.M[0]) < 1e-9)
check("+d_yaw: sila w prawo (Fy>0), nos w prawo (Mz>0)", wy.F[1] > 0 and wy.M[2] > 0)
check("symetria: pitch i yaw daja te same wielkosci (nos osiowosymetryczny)",
      abs(wy.F[1] + wp.F[2]) < 1e-9 and abs(wy.M[2] - wp.M[1]) < 1e-9)
wm = E.wrench(np.array([-5.0, 0.0]), fs())
check("antysymetria przy alfa=0: -d_pitch daje przeciwny moment",
      abs(wm.M[1] + wp.M[1]) < 1e-9 and abs(wm.F[2] + wp.F[2]) < 1e-9)
d1 = E.wrench(np.array([1.0, 0.0]), fs())
# Obrot nosa o delta obraca tez jego sile osiowa: skladowa normalna +CA*delta,
# stad dFz = -(CN_alfa - CA) * delta * qS (tu CN_alfa = 2/rad, CA = 0.1).
check("liniowosc dla malych wychylen: dFz = -(CN_alfa - CA)*delta*qS (+-1%)",
      abs(d1.F[2] / (-(2.0 - 0.1) * np.radians(1.0) * qS) - 1.0) < 0.01, f"({d1.F[2]:.4f} N)")
arm = d1.M[1] / -d1.F[2]
arm_geo = (0.71 - 0.225) + (0.225 - 0.466 * 0.225)
check("ramie momentu = (xcg - przegub) + (przegub - CP nosa)",
      abs(arm - arm_geo) < 0.01, f"({arm:.4f} vs {arm_geo:.4f} m)")
w4 = E.wrench(np.array([4.0, 0.0]), fs(a=4.0))
F4, M4 = LM.load(0.8, 4.0, 0.0, 4.0, 0.0, 0.71)
F0, M0 = LM.load(0.8, 4.0, 0.0, 0.0, 0.0, 0.71)
check("wezel siatki (alfa=4, d_pitch=4): przyrost = generator (lokalny kat nosa 8 deg)",
      np.allclose(w4.F, (F4 - F0) * 1.0e4, atol=1e-9) and np.allclose(w4.M, (M4 - M0) * 1.0e4, atol=1e-9))
wc = E.wrench(np.array([12.0, 9.0]), fs())
check("limit stozkowy: (12, 9) deg -> (8, 6) deg",
      abs(wc.diag["d_pitch_act"] - 8.0) < 1e-9 and abs(wc.diag["d_yaw_act"] - 6.0) < 1e-9)
wx = E.wrench(np.array([5.0, 0.0]), fs(xcg=0.81))
check("przesuniecie xcg o 0.1 m zmienia My o 0.1 m * Fz",
      abs((wx.M[1] - wp.M[1]) - 0.1 * (-wp.F[2])) < 1e-9)
check("brak q_dyn -> zerowy wrench", np.allclose(E.wrench(np.array([5.0, 0.0]), fs(q=0.0)).M, 0))
try:
    movable_nose_effector(T, SimpleNamespace(S_ref=S_REF, d_ref=1.285), cfg)
    bad = False
except ValueError:
    bad = True
check("normalizacja tablicy != modelu (np. LREF 1.285) -> ValueError", bad)

with redirect_stdout(io.StringIO()):
    TP = placeholder_nose_table(cfg)
check("placeholder = metoda uproszczona z k = 0: screening_low, osie nosa, x_ref = xcg_ref",
      TP.fidelity == "screening_low" and TP.params["carryover"] == 0.0
      and TP.axis_names == T.axis_names and abs(TP.x_ref - cfg.mass.xcg_ref) < 1e-12)
cfg.movable_nose.aero_table = str(TMP / "brak_tablicy_nosa.npz")
try:
    build_movable_nose_control(cfg, GEOMT, None)
    missing = False
except FileNotFoundError:
    missing = True
check("brak pliku tablicy -> FileNotFoundError ze wskazowka", missing)
tp = T.save(TMP / "nose_increments_test.npz")
cfg.movable_nose.aero_table = str(tp)
from control import ConstantCommander
csf = build_movable_nose_control(cfg, GEOMT, ConstantCommander({"d_pitch": 5.0}))
wf = csf.effectors[0].wrench(np.array([5.0, 0.0]), fs())
check("tablica z pliku .npz (aero_table w YAML) daje ten sam wrench",
      np.allclose(wf.F, wp.F) and np.allclose(wf.M, wp.M))
cfg.movable_nose.aero_table = None

# ---------------------------------------------------------------------------
print("\nC2. Przenoszenie sily na kadlub (carryover)")
WK = {}
for kc in (0.0, 0.5, 1.0):
    with redirect_stdout(io.StringIO()):
        Ek = movable_nose_effector(screening_nose_table(cfg, carryover=kc, step_deg=5.0), GEOMT, cfg)
    WK[kc] = (Ek.wrench(np.array([5.0, 0.0]), fs()), Ek.wrench(np.array([5.0, 0.0]), fs(xcg=0.81)))
w_0, w_1, w_h = WK[0.0][0], WK[1.0][0], WK[0.5][0]
check("k = 1: sila normalna netto = 0 (teoria smuklego ciala)", abs(w_1.F[2]) < 1e-9,
      f"({w_1.F[2]:.2e} N)")
check("k = 1: czysta para — moment niezalezny od xcg",
      abs(WK[1.0][1].M[1] - w_1.M[1]) < 1e-9 and w_1.M[1] > 0)
arm_couple = w_1.M[1] / -w_0.F[2]
# Ramie ~ (przegub - CP nosa); obrocona sila osiowa nosa (CA*delta) dodaje
# wlasny moment, stad kilka procent wiecej niz z samej geometrii.
check("k = 1: ramie pary ~ przegub - CP nosa (+-10%)",
      abs(arm_couple / (0.225 - 0.466 * 0.225) - 1.0) < 0.10, f"({arm_couple:.4f} m)")
check("k = 0.5: sila i moment w polowie miedzy ograniczeniami",
      abs(w_h.F[2] - 0.5 * w_0.F[2]) < 1e-9 and abs(w_h.M[1] - 0.5 * (w_0.M[1] + w_1.M[1])) < 1e-9)
check("autorytet: k = 0 (gorne) > k = 1 (dolne), stosunek ~ 4.8 przy xcg 0.71",
      w_0.M[1] / w_1.M[1] > 4.0, f"({w_0.M[1]:.3f} / {w_1.M[1]:.3f} N*m)")

# ---------------------------------------------------------------------------
print("\nD. W modelu 6DOF")
try:
    with redirect_stdout(io.StringIO()):
        from aero import get_aero_model
        AERO = get_aero_model("rocket_70mm_baseline", method="missile_datcom", force_rerun=False)
except Exception as exc:
    AERO = None
    print(f"  [SKIP] brak aero rocket_70mm_baseline ({type(exc).__name__})")
if AERO is not None:
    from control import ConstantCommander, StepCommander
    from control.movable_nose import build_movable_nose_control
    from core.solver6 import run_simulation_6dof
    from core.state6 import State6DOF
    from forces.force_model6 import ForceModel6DOF, PropulsionConfig6DOF, RocketGeometry6DOF
    from models.atmosphere import create_atmosphere
    from models.gravity import create_gravity
    from models.launcher import LauncherConfig
    from models.mass6 import ConstantIxx, MassModel6DOF

    GEOM = RocketGeometry6DOF.from_diameter(0.070, xcp=0.95)

    def model(cs):
        mass = MassModel6DOF(m_full=3.43, m_empty=3.42, t_burn=1.0, xcg_full=0.71,
                             xcg_empty=0.71, Iyy_full=0.532, Iyy_empty=0.532,
                             ixx_model=ConstantIxx(0.0028))
        return ForceModel6DOF(atmosphere=create_atmosphere("ISA"), mass_model=mass,
                              aero_model=AERO, gravity=create_gravity("constant"),
                              geometry=GEOM, propulsion=PropulsionConfig6DOF(thrust=0.0),
                              launcher=LauncherConfig(L_rail=0.0), control=cs)

    st = State6DOF.initial(elevation_deg=60.0, azimuth_deg=0.0, speed_0=250.0)
    x = st.to_numpy(include_rail=True)
    b = model(None).derivatives(0.0, x)
    dp = model(build_movable_nose_control(cfg, GEOM, ConstantCommander({"d_pitch": 5.0}),
                                          table=T)).derivatives(0.0, x)
    dy = model(build_movable_nose_control(cfg, GEOM, ConstantCommander({"d_yaw": 5.0}),
                                          table=T)).derivatives(0.0, x)
    check("d_pitch = +5 deg -> dq/dt > 0 (nos w gore), dr/dt bez zmian",
          dp[11] - b[11] > 0 and abs(dp[12] - b[12]) < 1e-9)
    check("d_yaw = +5 deg -> dr/dt > 0 (nos w prawo)", dy[12] - b[12] > 0)

    cs = build_movable_nose_control(cfg, GEOM, StepCommander(0.3, 3.0, "d_pitch", duration_s=0.5),
                                    table=T)
    r0 = run_simulation_6dof(model(None), st, t_max=1.5, dt_output=0.01, z_ground=-1e9)
    r1 = run_simulation_6dof(model(cs), st, t_max=1.5, dt_output=0.01, z_ground=-1e9)
    i = int(np.argmin(np.abs(r1.t - 0.6)))
    check("impuls d_pitch: pochylenie rosnie wzgledem lotu bez sterowania, lot stabilny",
          r1.status == "ok" and r1.theta[i] > r0.theta[i]
          and np.degrees(np.max(np.abs(r1.alpha))) < 10.0,
          f"(dtheta={np.degrees(r1.theta[i] - r0.theta[i]):+.3f} deg)")

# ---------------------------------------------------------------------------
print("\nE. Tablica z DATCOM (datcom_nose.out)")
RUN = ROOT / "datcom_runs" / "rocket_70mm_movable_nose"
if not (RUN / "datcom_nose.out").exists():
    SKIP += 1
    print("  [SKIP] brak datcom_nose.out — uruchom na Windows: "
          "python run_control_datcom.py nose --case rocket_70mm_movable_nose --run")
else:
    with redirect_stdout(io.StringIO()):
        TD = build_nose_table(RUN)
    i2 = int(np.argmin(np.abs(TD.alpha_deg - 2.0)))
    cna = TD.coeffs["CN"][i2] / np.radians(TD.alpha_deg[i2])
    check("tablica: LREF = srednica, przegub (XCG) = 0.225 m",
          abs(TD.d_ref - 0.070) < 1e-6 and abs(TD.hinge_x - 0.225) < 1e-6)
    check("CN(0) = 0 i CN rosnie z alfa (kazdy Mach)",
          np.allclose(TD.coeffs["CN"][0], 0.0, atol=1e-4)
          and np.all(np.diff(TD.coeffs["CN"], axis=0) > -1e-4))
    check("CN_alfa nosa przy malym alfa ~ 2/rad (teoria smuklego ciala, 1.5..3.0)",
          np.all((cna > 1.5) & (cna < 3.0)), f"({np.round(cna, 2)})")
    check("CM wzgledem przegubu > 0 dla alfa > 0 (srodek nacisku przed przegubem)",
          np.all(TD.coeffs["CM"][1:] > 0))
    check("CA nosa dodatnie i male (< 0.5)",
          np.all(TD.coeffs["CA"] > 0) and np.all(TD.coeffs["CA"] < 0.5))

# ---------------------------------------------------------------------------
print("\n" + "=" * 68)
total = PASS + FAIL
print(f"  Wynik: {PASS}/{total} testow zaliczonych" + (f", {SKIP} pominietych" if SKIP else ""))
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
