"""
tests/test_rotating_section.py
===============================
RotatingSectionEffector — stery na obracajacej sie sekcji przedniej dual-spin.

  A) phi_rel = 0: zachowanie jak efektor wewnetrzny, ale roll trafia do
     Mx_fwd (sekcja przednia), nie do M[0].
  B) phi_rel = 90 deg, tryb "section": wychylenie pitch sekcji daje moment
     YAW w ukladzie ciala (ta sama wartosc), pitch ~ 0.
  C) Dowolny phi_rel: obrot zachowuje wielkosc momentu i sily poprzecznej.
  D) Tryb "body": kompensacja fazy — moment w ukladzie ciala NIE zalezy od
     phi_rel (dla stalej tablicy pochodnych jest identyczny jak przy phi=0).
  E) Stan lotu w ukladzie sekcji: alpha/beta i q/r obrocone, p = p_fwd.
  F) W modelu sil dual-spin: przy phi_rel = 90 deg komenda pitch sekcji
     zmienia dr/dt (yaw ciala), a d_roll zmienia tylko dp_fwd/dt.

Uruchomienie:  python3 tests/test_rotating_section.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from control import (AeroSurfaceEffector, ConstantCommander, ControlSystem,
                     PassthroughActuator, RotatingSectionEffector)
from control.derivatives import ControlDerivTable
from control.demo_model import demo_aero
from control.effectors.base import Effector
from control.types import ControlWrench, FlightState
from core.state6 import IDX_PFWD, State6DOF
from datcom_io.config_reader import DualSpinConfig, DualSpinSection
from forces.force_model6 import (ForceModel6DOF, PropulsionConfig6DOF,
                                 RocketGeometry6DOF)
from models.atmosphere import create_atmosphere
from models.gravity import create_gravity
from models.launcher import LauncherConfig
from models.mass6 import ConstantIxx, MassModel6DOF

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {extra}")


S_REF, D_REF = np.pi * 0.07**2 / 4, 0.070
A = np.deg2rad(np.array([-10., 0., 10.]))
MACH = np.array([0.3, 0.8, 1.2])
ONES = np.ones((3, 3))
# Uklad krzyzowy jak z DATCOM: Cn_d = -Cm_d, CY_d = -CN_d.
TAB = ControlDerivTable(alpha_rad=A, mach=MACH,
                        Cm_delta=40.0 * ONES, Cn_delta=-40.0 * ONES,
                        Cl_delta=1.2 * ONES, CN_delta=1.1 * ONES,
                        CY_delta=-1.1 * ONES, xcg_ref=0.71, S_ref=S_REF, d_ref=D_REF)
INNER = AeroSurfaceEffector(TAB, S_ref=S_REF, d_ref=D_REF, name="canards")


def fs(phi_deg=0.0, alpha=0.0, beta=0.0, q=0.0, r=0.0, p_fwd=0.0):
    return FlightState(t=0.0, alpha=alpha, beta=beta, mach=0.8, q_dyn=1.0e4,
                       speed=270.0, q=q, r=r, p=50.0, p_fwd=p_fwd,
                       phi_rel=np.deg2rad(phi_deg))


def close(a, b, tol=1e-9):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=1e-9)


print("=" * 68)
print("TEST STEROW NA OBRACAJACEJ SIE SEKCJI (RotatingSectionEffector)")
print("=" * 68)

# ---------------------------------------------------------------------------
print("\n0. AeroSurfaceEffector — sila spojna z momentem (M = r x F)")
w = INNER.wrench(np.array([5.0, 5.0, 0.0]), fs())
# Powierzchnia PRZED xcg (Cm_d > 0 przy CN_d > 0): r = (L, 0, 0), L > 0
#   My = -L*Fz  i  Mz = +L*Fy  ->  ramie z pitch i z yaw musi byc to samo.
L_pitch, L_yaw = -w.M[1] / w.F[2], w.M[2] / w.F[1]
check("dodatnie CN_delta daje sile w -Z (jak pasywna aero: FA_z = -CN*qS)",
      w.F[2] < 0.0 and w.M[1] > 0.0)
check("ramie z pary (My,Fz) = ramie z pary (Mz,Fy) > 0 (jeden punkt przylozenia)",
      L_pitch > 0 and abs(L_pitch - L_yaw) < 1e-9 * L_pitch, f"({L_pitch:.4f} vs {L_yaw:.4f} m)")

# ---------------------------------------------------------------------------
print("\nA. phi_rel = 0")
u = np.array([5.0, -3.0, 2.0])
w_in = INNER.wrench(u, fs())
w_rs = RotatingSectionEffector(INNER, verbose=False).wrench(u, fs())
check("pitch/yaw i sily jak efektor wewnetrzny",
      close(w_rs.M[1:], w_in.M[1:]) and close(w_rs.F, w_in.F))
check("roll -> Mx_fwd (sekcja przednia), M[0] = 0",
      abs(w_rs.M[0]) < 1e-15 and abs(w_rs.Mx_fwd - w_in.M[0]) < 1e-12)

# ---------------------------------------------------------------------------
print("\nB. phi_rel = 90 deg, tryb 'section'")
w0 = INNER.wrench(np.array([5.0, 0.0, 0.0]), fs())
w90 = RotatingSectionEffector(INNER, verbose=False).wrench(np.array([5.0, 0.0, 0.0]), fs(90.0))
check("pitch sekcji -> yaw ciala: Mz_B = My_S",
      abs(w90.M[2] - w0.M[1]) < 1e-9 * abs(w0.M[1]), f"({w90.M[2]:.4f} vs {w0.M[1]:.4f})")
check("pitch ciala ~ 0", abs(w90.M[1]) < 1e-9 * abs(w0.M[1]))
check("sila: Fz_B = Fy_S = 0, Fy_B = -Fz_S (y_S -> z_B, z_S -> -y_B przy 90 deg)",
      abs(w90.F[1] + w0.F[2]) < 1e-9 * abs(w0.F[2]) and abs(w90.F[2]) < 1e-9 * abs(w0.F[2]))

# ---------------------------------------------------------------------------
print("\nC. Dowolny phi_rel — obrot zachowuje wielkosci")
ok_m = ok_f = True
for ph in (-150.0, -37.0, 23.0, 137.0, 270.0):
    wi = INNER.wrench(u, fs(0.0))
    wr = RotatingSectionEffector(INNER, verbose=False).wrench(u, fs(ph))
    ok_m &= abs(np.hypot(*wr.M[1:]) - np.hypot(*wi.M[1:])) < 1e-9 * np.hypot(*wi.M[1:])
    ok_f &= abs(np.hypot(*wr.F[1:]) - np.hypot(*wi.F[1:])) < 1e-9 * np.hypot(*wi.F[1:])
check("|M_poprzeczny| zachowany", ok_m)
check("|F_poprzeczna| zachowana", ok_f)

# ---------------------------------------------------------------------------
print("\nD. Tryb 'body' — kompensacja fazy")
ref = INNER.wrench(u, fs(0.0))
eff_b = RotatingSectionEffector(INNER, verbose=False, command_frame="body")
ok = True
for ph in (0.0, 37.0, 90.0, 180.0, -120.0):
    wb = eff_b.wrench(u, fs(ph))
    ok &= close(wb.M[1:], ref.M[1:], tol=1e-9) and close(wb.F[1:], ref.F[1:], tol=1e-9)
check("moment i sila w ukladzie ciala niezalezne od phi_rel", ok)
wb90 = eff_b.wrench(np.array([5.0, 0.0, 0.0]), fs(90.0))
check("przy 90 deg komenda pitch ciala realizowana wychyleniem 'yaw' sekcji",
      abs(wb90.diag["d_pitch_sec"]) < 1e-9 and abs(abs(wb90.diag["d_yaw_sec"]) - 5.0) < 1e-9,
      f"(sec: {wb90.diag['d_pitch_sec']:.3f}, {wb90.diag['d_yaw_sec']:.3f})")
try:
    RotatingSectionEffector(INNER, verbose=False, command_frame="inertial")
    raised = False
except ValueError:
    raised = True
check("nieznany command_frame -> ValueError", raised)

# ---------------------------------------------------------------------------
print("\nD2. Rozdzial momentu przechylajacego (roll_direct_table)")
TAB_DIR = ControlDerivTable(alpha_rad=A, mach=MACH,
                            Cm_delta=0 * ONES, Cn_delta=0 * ONES,
                            Cl_delta=-4.0 * ONES, CN_delta=0 * ONES,
                            CY_delta=0 * ONES, xcg_ref=0.71, S_ref=S_REF, d_ref=D_REF)
ur = np.array([0.0, 0.0, 5.0])
w_tot = RotatingSectionEffector(INNER, verbose=False).wrench(ur, fs(30.0))
w_spl = RotatingSectionEffector(INNER, roll_direct_table=TAB_DIR).wrench(ur, fs(30.0))
qSd = 1.0e4 * S_REF * D_REF
d = np.deg2rad(5.0)
check("bez tablicy: caly Cl_total na glowice",
      abs(w_tot.Mx_fwd - 1.2 * d * qSd) < 1e-12 and abs(w_tot.M[0]) < 1e-15)
check("z tablica: glowica = Cl_direct, tyl = Cl_total - Cl_direct",
      abs(w_spl.Mx_fwd - (-4.0) * d * qSd) < 1e-12
      and abs(w_spl.M[0] - (1.2 + 4.0) * d * qSd) < 1e-12)
import io
from contextlib import redirect_stdout
_buf = io.StringIO()
with redirect_stdout(_buf):
    RotatingSectionEffector(INNER)
check("bez tablicy i verbose: ostrzezenie przy tworzeniu efektora",
      "brak roll_direct_table" in _buf.getvalue())
check("suma obu sekcji = moment calej konfiguracji",
      abs(w_spl.Mx_fwd + w_spl.M[0] - w_tot.Mx_fwd) < 1e-12)

# ---------------------------------------------------------------------------
print("\nE. Stan lotu w ukladzie sekcji")
fss = RotatingSectionEffector.section_state(fs(90.0, alpha=0.1, q=0.3, r=-0.2, p_fwd=4.0))
check("phi=90: alpha_S = 0, beta_S = alpha_B (plaszczyzny zamienione)",
      abs(fss.alpha) < 1e-12 and abs(fss.beta - 0.1) < 1e-12, f"({fss.alpha:.4f}, {fss.beta:.4f})")
check("phi=90: q_S = r_B, r_S = -q_B, p_S = p_fwd",
      abs(fss.q + 0.2) < 1e-12 and abs(fss.r + 0.3) < 1e-12 and fss.p == 4.0)

# ---------------------------------------------------------------------------
print("\nF. W modelu sil dual-spin (phi_rel = 90 deg)")


def model(control=None):
    aero = demo_aero(with_roll_damping=True, with_fin_cant=False)
    ds = DualSpinConfig(enabled=True, bearing_x=0.514, bearing_friction=0.0,
                        forward=DualSpinSection(mass=1.47, Ixx=0.0005, xcg=0.257, Clp=0.0),
                        aft=DualSpinSection(mass=2.73, Ixx=0.0027, xcg=0.90, Clp=0.0))
    mass = MassModel6DOF(m_full=4.2, m_empty=4.19, t_burn=1.0, xcg_full=0.71, xcg_empty=0.71,
                         Iyy_full=0.646, Iyy_empty=0.646, ixx_model=ConstantIxx(0.0032))
    return ForceModel6DOF(atmosphere=create_atmosphere("ISA"), mass_model=mass, aero_model=aero,
                          gravity=create_gravity("constant"),
                          geometry=RocketGeometry6DOF.from_diameter(0.070, xcp=0.95),
                          propulsion=PropulsionConfig6DOF(thrust=0.0),
                          launcher=LauncherConfig(L_rail=0.0),
                          cfg=SimpleNamespace(dual_spin=ds), control=control)


st = State6DOF.initial(elevation_deg=70.0, azimuth_deg=0.0, speed_0=250.0)
st.phi_rel = np.deg2rad(90.0)
x = st.to_numpy(include_rail=True, include_pfwd=True)


def ctrl(u):
    cmd = dict(zip(("d_pitch", "d_yaw", "d_roll"), u))
    return ControlSystem(ConstantCommander(cmd), PassthroughActuator(),
                         [RotatingSectionEffector(INNER, verbose=False)])


b = model().derivatives(0.0, x)
dp_ = model(ctrl([5.0, 0.0, 0.0])).derivatives(0.0, x)
check("pitch sekcji przy 90 deg -> zmienia dr/dt, dq/dt ~ bez zmian",
      abs(dp_[12] - b[12]) > 1.0 and abs(dp_[11] - b[11]) < 1e-6 * abs(dp_[12] - b[12]),
      f"(ddq={dp_[11]-b[11]:.3e}, ddr={dp_[12]-b[12]:.3e})")
dr_ = model(ctrl([0.0, 0.0, 5.0])).derivatives(0.0, x)
check("d_roll -> tylko dp_fwd/dt (sekcja przednia), dp_aft/dt bez zmian",
      abs(dr_[IDX_PFWD] - b[IDX_PFWD]) > 1.0 and abs(dr_[10] - b[10]) < 1e-12)

# ---------------------------------------------------------------------------
print("\n" + "=" * 68)
total = PASS + FAIL
print(f"  Wynik: {PASS}/{total} testow zaliczonych")
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
