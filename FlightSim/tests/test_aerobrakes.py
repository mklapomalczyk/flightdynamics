"""
tests/test_aerobrakes.py
========================
Hamulce aerodynamiczne (control_type: aerobrakes) — panele wysuwane
niezaleznie, tablica JEDNEGO panelu + PanelIncrementEffector, metoda
uproszczona etapu przesiewowego (screening_aerobrake_table).

  A) Konfiguracja i walidacja.
  B) Model "czystego oporu" (parametry niepewnosci = 0): zero gdy schowane,
     opor symetryczny bez momentow, moment z niesymetrii = D * r (znaki
     pitch/yaw), mikser (d_pitch, d_yaw, brake), tryb per_panel, efekt
     "lotki" przy alfa, spojnosc obrotu paneli (pitch <-> yaw).
  C) Parametry niepewnosci: radial_factor (zawias front/rear), k_cross
     (nawietrzna/zawietrzna), fin_shading (spadek statecznosci; brak przy
     panelach miedzy statecznikami).
  D) Plik .npz, fidelity, bledy.
  E) W modelu 6DOF: nizszy apogeum, d_pitch pochyla rakiete.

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
from control.aerobrakes import (MIXED_CHANNELS, aerobrake_effector, build_aerobrakes_control,
                                screening_aerobrake_table)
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
check("pola panelu: dlugosc 0.05, zawias front, tryb mixed, PHI1 = 0",
      ab.panel_length == 0.05 and ab.hinge == "front" and ab.command_mode == "mixed"
      and ab.roll_offset_deg == 0.0)
check("walidacja: zly zawias / tryb komendy -> ValueError",
      raises(src.replace("hinge:              front", "hinge:              side", 1))
      and raises(src.replace("command_mode:       mixed", "command_mode:       auto", 1)))

# ---------------------------------------------------------------------------
print("\nB. Model czystego oporu (parametry niepewnosci = 0)")
T0 = screening_aerobrake_table(cfg, k_cross=0.0, fin_shading=0.0, radial_factor=0.0)
E = aerobrake_effector(T0, GEOMT, cfg)
Q = 1.0e4
D90 = Q * ab.cd_plate * ab.panel_area
R90 = cfg.body.diameter / 2 + ab.panel_length / 2


def fs(a=0.0, b=0.0, q=Q, xcg=0.71):
    return FlightState(t=0.0, alpha=np.radians(a), beta=np.radians(b), mach=0.8, q_dyn=q,
                       speed=270.0, xcg=xcg)


def W(u, **kw):
    return E.wrench(np.array(u, float), fs(**kw))


check("tablica panelu: osie (mach, alpha, beta, brake), screening_low, parametry zapisane",
      T0.axis_names == ("mach", "alpha", "beta", "brake") and T0.fidelity == "screening_low"
      and T0.params == {"k_cross": 0.0, "fin_shading": 0.0, "radial_factor": 0.0}
      and T0.x_ref == cfg.mass.xcg_ref)
w0 = W([0, 0, 0], a=3.0)
check("schowane -> zerowy przyrost", np.allclose(w0.F, 0) and np.allclose(w0.M, 0))
ws = W([0, 0, 90])
check("symetryczne 90 deg: opor n*Cd*A*q w -X, bez sil bocznych i momentow",
      abs(ws.F[0] + ab.n_panels * D90) < 1e-6 and np.allclose(ws.F[1:], 0, atol=1e-9)
      and np.allclose(ws.M, 0, atol=1e-9), f"({ws.F[0]:.2f} N)")
check("opor ~ q_dyn", abs(W([0, 0, 90], q=2 * Q).F[0] / ws.F[0] - 2.0) < 1e-9)
wp = W([90, 0, 0])
check("d_pitch = +90: tylko panel gorny; My = +D*r (nos w gore), bez yaw/roll",
      abs(wp.M[1] - D90 * R90) < 1e-6 and abs(wp.M[2]) < 1e-9 and abs(wp.M[0]) < 1e-9,
      f"({wp.M[1]:.3f} vs {D90 * R90:.3f} N*m)")
wy = W([0, 90, 0])
check("d_yaw = +90: panel prawy; Mz = +D*r (nos w prawo)",
      abs(wy.M[2] - D90 * R90) < 1e-6 and abs(wy.M[1]) < 1e-9)
check("d_pitch = -90: panel dolny; My = -D*r", abs(W([-90, 0, 0]).M[1] + D90 * R90) < 1e-6)
check("mikser: (d_pitch 30, brake 30) -> panele (60, 30, 0, 30)",
      np.allclose(E.panel_deflections(np.array([30.0, 0.0, 30.0])), [60, 30, 0, 30]))
check("limity: brake -10 -> 0, panel 120 -> 90",
      E.commands(np.array([0, 0, -10.0]))["brake"] == 0.0
      and E.panel_deflections(np.array([60.0, 0, 60.0]))[0] == 90.0)
cfg.aerobrakes.command_mode = "per_panel"
Ep = aerobrake_effector(T0, GEOMT, cfg)
cfg.aerobrakes.command_mode = "mixed"
check("per_panel: kanaly brake_1..4, te same panele -> ten sam wrench",
      Ep.channels == ("brake_1", "brake_2", "brake_3", "brake_4")
      and np.allclose(Ep.wrench(np.array([60.0, 30, 0, 30]), fs()).M, W([30, 0, 30]).M))
wa = W([0, 0, 90], a=5.0)
check("alfa = 5, symetrycznie: opor wzdluz predkosci -> sila w gore za xcg, "
      "moment przywracajacy (efekt lotki)", wa.F[2] < 0 and wa.M[1] < 0,
      f"(Fz={wa.F[2]:.2f} N, My={wa.M[1]:.3f} N*m)")
cfg.aerobrakes.command_mode = "per_panel"
Ep = aerobrake_effector(T0, GEOMT, cfg)
cfg.aerobrakes.command_mode = "mixed"
m_top = Ep.wrench(np.array([90.0, 0, 0, 0]), fs(a=6.0)).M[1]
m_right = Ep.wrench(np.array([0, 90.0, 0, 0]), fs(b=-6.0)).M[2]
check("obrot paneli: panel gorny przy alfa=6 == panel prawy przy beta=-6 (My <-> Mz)",
      abs(m_top - m_right) < 1e-9, f"({m_top:.4f} vs {m_right:.4f})")

# ---------------------------------------------------------------------------
print("\nC. Parametry niepewnosci")


def effector(**p):
    return aerobrake_effector(screening_aerobrake_table(cfg, **{**dict(
        k_cross=0.0, fin_shading=0.0, radial_factor=0.0), **p}), GEOMT, cfg)


m0 = effector().wrench(np.array([50.0, 0, 0]), fs()).M[1]
m1 = effector(radial_factor=1.0).wrench(np.array([50.0, 0, 0]), fs()).M[1]
cfg.aerobrakes.hinge = "rear"
m1r = effector(radial_factor=1.0).wrench(np.array([50.0, 0, 0]), fs()).M[1]
cfg.aerobrakes.hinge = "front"
check("radial_factor: zawias front (sila do osi za xcg) zwieksza moment, rear zmniejsza",
      m1 > m0 > m1r, f"({m1r:.3f} < {m0:.3f} < {m1:.3f} N*m)")
Ek = effector(k_cross=2.0)
up = Ek.wrench(np.array([90.0, 0, 0]), fs(a=6.0)).M[1]
dn = -Ek.wrench(np.array([-90.0, 0, 0]), fs(a=6.0)).M[1]
check("k_cross: przy alfa > 0 panel dolny (nawietrzny) skuteczniejszy niz gorny",
      dn > up > 0, f"(gorny {up:.3f}, dolny {dn:.3f} N*m)")
ms0 = effector().wrench(np.array([0, 0, 90.0]), fs(a=5.0)).M[1]
ms1 = effector(fin_shading=0.8).wrench(np.array([0, 0, 90.0]), fs(a=5.0)).M[1]
check("fin_shading: panele w linii statecznikow zmniejszaja statecznosc (My rosnie)",
      ms1 > ms0, f"({ms0:.3f} -> {ms1:.3f} N*m)")
check("fin_shading bez wplywu przy alfa = 0",
      np.allclose(effector(fin_shading=0.8).wrench(np.array([0, 0, 90.0]), fs()).M, 0, atol=1e-9))
cfg.aerobrakes.roll_offset_deg = 45.0
ms2 = effector(fin_shading=0.8).wrench(np.array([0, 0, 90.0]), fs(a=5.0)).M[1]
ms2_0 = effector().wrench(np.array([0, 0, 90.0]), fs(a=5.0)).M[1]
cfg.aerobrakes.roll_offset_deg = 0.0
check("panele posrodku miedzy statecznikami (PHI1 = 45): brak zacienienia",
      abs(ms2 - ms2_0) < 1e-9)

# ---------------------------------------------------------------------------
print("\nD. Plik, wiarygodnosc, bledy")
T = screening_aerobrake_table(cfg)
cfg.aerobrakes.aero_table = str(TMP / "brak.npz")
try:
    build_aerobrakes_control(cfg, GEOMT, None)
    missing = False
except FileNotFoundError:
    missing = True
check("brak pliku tablicy -> FileNotFoundError ze wskazowka", missing)
cfg.aerobrakes.aero_table = str(T.save(TMP / "aerobrake_panel.npz"))
CMD = ConstantCommander({"brake": 90.0}, channels=MIXED_CHANNELS)
cs = build_aerobrakes_control(cfg, GEOMT, CMD)
T2 = cs.effectors[0].table
check("plik .npz: ten sam wrench, fidelity i parametry zachowane",
      np.allclose(cs.effectors[0].wrench(np.array([30.0, 10, 40]), fs(a=4.0)).M,
                  aerobrake_effector(T, GEOMT, cfg).wrench(np.array([30.0, 10, 40]), fs(a=4.0)).M)
      and T2.fidelity == "screening_low" and T2.params == T.params)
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
print("\nE. W modelu 6DOF")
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
    cfg.actuator.type = "zero_order"    # natychmiastowe wysuniecie (test fizyki, nie napedu)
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
    CP = ConstantCommander({"d_pitch": 90.0}, channels=MIXED_CHANNELS)
    x0 = st.to_numpy(include_rail=True)
    dq = model(build_aerobrakes_control(cfg, GEOM, CP, table=T)).derivatives(0.0, x0)[11] \
        - b.derivatives(0.0, x0)[11]
    check("6DOF: d_pitch = +90 (panel gorny) -> dq/dt > 0 (nos w gore)", dq > 0,
          f"(dq/dt = {dq:+.3f} rad/s^2)")

print("\n" + "=" * 68)
print(f"  Wynik: {PASS}/{PASS + FAIL} testow zaliczonych")
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
