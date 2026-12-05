"""
tests/test_aerobrakes.py
========================
Hamulce aerodynamiczne (control_type: aerobrakes) — szkielet tablicowy.

  A) Konfiguracja i walidacja (polozenie w kadlubie, max > 0, sekcja wymagana).
  B) Tablica zastepcza (opor plyty) i efektor: zero gdy schowane, opor w -X
     proporcjonalny do q*sin(wysuniecie), brak momentow przy samym CA,
     limit 0 .. max, brak pliku tablicy -> FileNotFoundError, plik .npz.
  C) W modelu 6DOF: wieksze opoznienie i nizszy apogeum.

Uruchomienie:  python3 tests/test_aerobrakes.py
"""

import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from control import ConstantCommander
from control.aerobrakes import (aerobrake_effector, build_aerobrakes_control,
                                placeholder_aerobrake_table)
from control.types import FlightState
from datcom_io.config_reader import load_config

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {extra}")


CFG = ROOT / "configurations" / "rocket_70mm_aerobrakes.yaml"
TMP = Path(tempfile.mkdtemp())
S_REF, D_REF = np.pi * 0.070 ** 2 / 4, 0.070
GEOMT = SimpleNamespace(S_ref=S_REF, d_ref=D_REF)


def raises(text):
    p = TMP / "ab_bad.yaml"
    p.write_text(text)
    try:
        with redirect_stdout(io.StringIO()):
            load_config(str(p))
    except ValueError:
        return True
    return False


print("=" * 68)
print("TEST HAMULCOW AERODYNAMICZNYCH (aerobrakes)")
print("=" * 68)

# ---------------------------------------------------------------------------
print("\nA. Konfiguracja")
with redirect_stdout(io.StringIO()):
    cfg = load_config(str(CFG))
ab = cfg.aerobrakes
check("control_type == aerobrakes, 4 panele, max 90 deg, aero_table domyslnie",
      cfg.control_type == "aerobrakes" and ab.n_panels == 4 and ab.max_deployment_deg == 90.0
      and ab.aero_table is None and 0.0 < ab.position_x < cfg.body.length)
src = CFG.read_text()
check("walidacja: hamulce poza kadlubem -> ValueError",
      raises(src.replace("position_x:         0.900", "position_x:         9.900", 1)))
check("walidacja: max_deployment_deg <= 0 -> ValueError",
      raises(src.replace("max_deployment_deg: 90.0", "max_deployment_deg: 0.0", 1)))
check("walidacja: brak sekcji aerobrakes -> ValueError",
      raises(src.replace("aerobrakes:\n", "aerobrakes_x:\n", 1)))

# ---------------------------------------------------------------------------
print("\nB. Tablica zastepcza i efektor")
T = placeholder_aerobrake_table(cfg)
dca_max = ab.n_panels * ab.cd_plate * ab.panel_area / S_REF
check("tablica: osie (mach, brake), oznaczona PLACEHOLDER, x_ref = polozenie hamulcow",
      T.axis_names == ("mach", "brake") and "PLACEHOLDER" in T.source and T.x_ref == ab.position_x)
check("dCA(0) = 0, dCA(max) = n*Cd*A/S_ref",
      T.lookup({"mach": 0.8, "brake": 0.0})["CA"] == 0.0
      and abs(T.lookup({"mach": 0.8, "brake": 90.0})["CA"] - dca_max) < 1e-12)
E = aerobrake_effector(T, GEOMT, cfg)


def fs(a=0.0, q=1.0e4, xcg=0.71):
    return FlightState(t=0.0, alpha=np.radians(a), beta=0.0, mach=0.8, q_dyn=q,
                       speed=270.0, xcg=xcg)


w0 = E.wrench(np.array([0.0]), fs(a=3.0))
check("schowane (0 deg) -> zerowy przyrost", np.allclose(w0.F, 0) and np.allclose(w0.M, 0))
w90 = E.wrench(np.array([90.0]), fs())
w30 = E.wrench(np.array([30.0]), fs())
check("wysuniete: opor w -X, bez sil bocznych i momentow (samo CA na osi)",
      w90.F[0] < 0 and np.allclose(w90.F[1:], 0) and np.allclose(w90.M, 0))
check("opor = q*S_ref*dCA_max przy pelnym wysunieciu",
      abs(w90.F[0] + 1.0e4 * S_REF * dca_max) < 1e-9, f"({w90.F[0]:.2f} N)")
check("opor ~ sin(wysuniecie): F(30)/F(90) = 0.5 (wezel siatki)",
      abs(w30.F[0] / w90.F[0] - 0.5) < 1e-9)
check("opor ~ q_dyn", abs(E.wrench(np.array([90.0]), fs(q=2.0e4)).F[0] / w90.F[0] - 2.0) < 1e-12)
check("limit: -10 -> 0, 120 -> 90 deg",
      E.commands(np.array([-10.0]))["brake"] == 0.0 and E.commands(np.array([120.0]))["brake"] == 90.0)
cfg.aerobrakes.aero_table = str(TMP / "brak.npz")
try:
    build_aerobrakes_control(cfg, GEOMT, None)
    missing = False
except FileNotFoundError:
    missing = True
check("brak pliku tablicy -> FileNotFoundError ze wskazowka", missing)
cfg.aerobrakes.aero_table = str(T.save(TMP / "aerobrake_increments.npz"))
CMD = ConstantCommander({"brake": 90.0}, channels=("brake",))
cs = build_aerobrakes_control(cfg, GEOMT, CMD)
wf = cs.effectors[0].wrench(np.array([90.0]), fs())
check("tablica z pliku .npz (aero_table w YAML) daje ten sam wrench", np.allclose(wf.F, w90.F))
cfg.aerobrakes.aero_table = None
try:
    with redirect_stdout(io.StringIO()):
        bad_cfg = load_config(str(ROOT / "configurations" / "rocket_70mm_baseline.yaml"))
    build_aerobrakes_control(bad_cfg, GEOMT, CMD, table=T)
    wrong = False
except ValueError:
    wrong = True
check("build_aerobrakes_control na konfiguracji bez hamulcow -> ValueError", wrong)

# ---------------------------------------------------------------------------
print("\nC. W modelu 6DOF")
try:
    with redirect_stdout(io.StringIO()):
        from aero import get_aero_model
        AERO = get_aero_model("rocket_70mm_baseline", method="missile_datcom", force_rerun=False)
except Exception as exc:
    AERO = None
    print(f"  [SKIP] brak aero rocket_70mm_baseline ({type(exc).__name__})")
if AERO is not None:
    from core.solver6 import run_simulation_6dof
    from core.state6 import State6DOF
    from forces.force_model6 import ForceModel6DOF, PropulsionConfig6DOF, RocketGeometry6DOF
    from models.atmosphere import create_atmosphere
    from models.gravity import create_gravity
    from models.launcher import LauncherConfig
    from models.mass6 import ConstantIxx, MassModel6DOF

    GEOM = RocketGeometry6DOF.from_diameter(0.070, xcp=0.95)

    def model(c):
        mass = MassModel6DOF(m_full=3.43, m_empty=3.42, t_burn=1.0, xcg_full=0.71,
                             xcg_empty=0.71, Iyy_full=0.532, Iyy_empty=0.532,
                             ixx_model=ConstantIxx(0.0028))
        return ForceModel6DOF(atmosphere=create_atmosphere("ISA"), mass_model=mass,
                              aero_model=AERO, gravity=create_gravity("constant"),
                              geometry=GEOM, propulsion=PropulsionConfig6DOF(thrust=0.0),
                              launcher=LauncherConfig(L_rail=0.0), control=c)

    st = State6DOF.initial(elevation_deg=80.0, azimuth_deg=0.0, speed_0=200.0)
    b = model(None)
    mb = model(build_aerobrakes_control(cfg, GEOM, CMD, table=T))
    r0 = run_simulation_6dof(b, st, t_max=40.0, dt_output=0.05)
    r1 = run_simulation_6dof(mb, st, t_max=40.0, dt_output=0.05)
    h0, h1 = -np.min(r0.z), -np.min(r1.z)
    # stabilnosc oceniana przy predkosci > 60 m/s (przy apogeum alfa rosnie naturalnie)
    fast = (r1.speed > 60.0) & (np.arange(len(r1.t)) < np.argmin(r1.z))
    check("6DOF: hamulce wysuniete -> nizszy apogeum, wznoszenie stabilne",
          r1.status == "ok" and h1 < h0 and np.degrees(np.max(np.abs(r1.alpha[fast]))) < 5.0,
          f"(apogeum {h0:.0f} -> {h1:.0f} m)")
    i = int(np.argmin(np.abs(r1.t - 1.0)))
    check("6DOF: po 1 s predkosc mniejsza niz bez hamulcow",
          r1.speed[i] < r0.speed[i], f"({r0.speed[i]:.1f} -> {r1.speed[i]:.1f} m/s)")

print("\n" + "=" * 68)
print(f"  Wynik: {PASS}/{PASS + FAIL} testow zaliczonych")
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
