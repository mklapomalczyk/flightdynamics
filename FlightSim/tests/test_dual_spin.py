"""
tests/test_dual_spin.py
========================
Model dual-spin (sekcja przednia obraca sie wzgledem tylnej na lozysku).
Sprawdzane na poziomie POCHODNYCH (zamrozony stan) i krotkiej symulacji:

  A) Uklad wektora stanu: [14] p_fwd, [15] phi_rel, stany aktuatora od 16;
     wynik bez dual-spin nie czyta p_fwd ze stanow aktuatora.
  B) Kinematyka: d(phi_rel)/dt = p_fwd - p_aft.
  C) Sprzezenie zyroskopowe z momentem pedu obu sekcji
         Hx = Ixx_aft*p + Ixx_fwd*p_fwd :
     - sekcje zsynchronizowane (p_fwd = p) -> dokladnie jak jedna bryla,
     - przod "odkrecony" (p_fwd = 0) -> roznica r*Ixx_fwd*p/Iyy (i q*... w yaw).
  D) Tarcie lozyska jest silą WEWNETRZNA: nie zmienia sumy
     Ixx_aft*dp + Ixx_fwd*dp_fwd.
  E) Moment przechylajacy sterowania: M[0] -> sekcja tylna, Mx_fwd -> sekcja
     przednia; bez dual-spin oba dzialaja na cala bryle. FlightState zawiera
     p_fwd i phi_rel.
  F) Symulacja: phi_rel = calka (p_fwd - p), stany aktuatora czytane z
     wlasciwego indeksu.
  G) Wlasne charakterystyki roll glowicy: tlumienie jako ulamek Clp rakiety
     (bezwzgledne Clp ma pierwszenstwo), moment od niesymetrii montazu =
     ulamek napedu rolla rakiety (zaklinowanie z korekta x4) + Cl0.

Uruchomienie:  python3 tests/test_dual_spin.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from control import ControlSystem, PassthroughActuator
from control.actuator import SecondOrderActuator
from control.commander import StepCommander
from control.demo_model import demo_aero
from control.effectors.base import Effector
from control.types import ControlWrench
from core.solver6 import run_simulation_6dof
from core.state6 import IDX_PFWD, IDX_PHIREL, SimResult6DOF, State6DOF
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


IXX_FWD, IXX_AFT = 0.0005, 0.0027          # suma = 0.0032 = Ixx modelu masy


def make_model(dual=True, friction=0.0, control=None, fwd_kw=None):
    aero = demo_aero(with_roll_damping=True, with_fin_cant=False)
    aero.CLL_table = 0.004 * np.ones_like(aero.CN_table)
    cfg = None
    if dual:
        ds = DualSpinConfig(
            enabled=True, bearing_x=0.514, bearing_friction=friction,
            forward=DualSpinSection(mass=1.47, Ixx=IXX_FWD, xcg=0.257,
                                    **({"Clp": 0.0} | (fwd_kw or {}))),
            aft=DualSpinSection(mass=2.73, Ixx=IXX_AFT, xcg=0.90, Clp=0.0))
        cfg = SimpleNamespace(dual_spin=ds)
    mass = MassModel6DOF(m_full=4.2, m_empty=4.19, t_burn=1.0,
                         xcg_full=0.71, xcg_empty=0.71,
                         Iyy_full=0.646, Iyy_empty=0.646,
                         ixx_model=ConstantIxx(IXX_FWD + IXX_AFT))
    return ForceModel6DOF(
        atmosphere=create_atmosphere("ISA"), mass_model=mass, aero_model=aero,
        gravity=create_gravity("constant"),
        geometry=RocketGeometry6DOF.from_diameter(0.070, xcp=0.95),
        propulsion=PropulsionConfig6DOF(thrust=0.0),
        launcher=LauncherConfig(L_rail=0.0), cfg=cfg, control=control)


def state_vec(p=30.0, q=2.0, r=-1.5, p_fwd=None, phi_rel=0.3, dual=True):
    """Zamrozony stan w locie (poza szyna); predkosci katowe w rad/s."""
    st = State6DOF.initial(elevation_deg=70.0, azimuth_deg=0.0, speed_0=250.0)
    st.w = 8.0                       # niezerowy kat natarcia
    st.p, st.qr, st.r = p, q, r
    if dual:
        st.p_fwd = p if p_fwd is None else p_fwd
        st.phi_rel = phi_rel
    return st.to_numpy(include_rail=True, include_pfwd=dual)


print("=" * 68)
print("TEST DUAL-SPIN (pochodne + krotka symulacja)")
print("=" * 68)

# ---------------------------------------------------------------------------
print("\nA. Uklad wektora stanu")
x = state_vec(p=30.0, p_fwd=5.0, phi_rel=0.7)
check("dual-spin: 16 skladowych, p_fwd na [14], phi_rel na [15]",
      len(x) == 16 and x[IDX_PFWD] == 5.0 and x[IDX_PHIREL] == 0.7)
check("bez dual-spin: 14 skladowych", len(state_vec(dual=False)) == 14)

t = np.array([0.0, 1.0])
y = np.zeros((20, 2)); y[14] = 7.0             # 14 + 6 stanow aktuatora
y[6] = 1.0                                       # kwaternion jednostkowy
r_nd = SimResult6DOF.from_raw(t, y, ctrl_idx=14, dual_spin=False)
check("wynik bez dual-spin NIE czyta p_fwd ze stanu aktuatora",
      np.all(r_nd.p_fwd == 0.0) and np.all(r_nd.d_pitch_act == 7.0))
y2 = np.zeros((22, 2)); y2[6] = 1.0; y2[14] = 3.0; y2[15] = 0.5; y2[16] = 9.0
r_d = SimResult6DOF.from_raw(t, y2, ctrl_idx=16, dual_spin=True)
check("wynik dual-spin: p_fwd, phi_rel i aktuator od indeksu 16",
      np.all(r_d.p_fwd == 3.0) and np.all(r_d.phi_rel == 0.5)
      and np.all(r_d.d_pitch_act == 9.0))

# ---------------------------------------------------------------------------
print("\nB. Kinematyka phi_rel")
m_ds = make_model(dual=True)
dx = m_ds.derivatives(0.0, state_vec(p=30.0, p_fwd=4.0))
check("dlugosc pochodnych dual-spin = 16", len(dx) == 16)
check("d(phi_rel)/dt = p_fwd - p", abs(dx[IDX_PHIREL] - (4.0 - 30.0)) < 1e-12)

# ---------------------------------------------------------------------------
print("\nC. Sprzezenie zyroskopowe (moment pedu obu sekcji)")
m_1 = make_model(dual=False)
d1 = m_1.derivatives(0.0, state_vec(p=30.0, dual=False))
d_sync = m_ds.derivatives(0.0, state_vec(p=30.0, p_fwd=30.0))
check("p_fwd = p: dq/dt i dr/dt identyczne jak dla jednej bryly",
      abs(d_sync[11] - d1[11]) < 1e-9 * max(1.0, abs(d1[11]))
      and abs(d_sync[12] - d1[12]) < 1e-9 * max(1.0, abs(d1[12])),
      f"(dq {d_sync[11]:.6g} vs {d1[11]:.6g}, dr {d_sync[12]:.6g} vs {d1[12]:.6g})")

p, q, r, Iyy = 30.0, 2.0, -1.5, 0.646
d_desp = m_ds.derivatives(0.0, state_vec(p=p, q=q, r=r, p_fwd=0.0))
exp_dq = r * IXX_FWD * p / Iyy           # przod nie wiruje -> mniejsze Hx
exp_dr = -q * IXX_FWD * p / Iyy
check("p_fwd = 0: przyrost dq/dt = r*Ixx_fwd*p/Iyy",
      abs((d_desp[11] - d1[11]) - exp_dq) < 1e-9, f"({d_desp[11]-d1[11]:.3e} vs {exp_dq:.3e})")
check("p_fwd = 0: przyrost dr/dt = -q*Ixx_fwd*p/Iyy",
      abs((d_desp[12] - d1[12]) - exp_dr) < 1e-9, f"({d_desp[12]-d1[12]:.3e} vs {exp_dr:.3e})")

# ---------------------------------------------------------------------------
print("\nD. Tarcie lozyska — moment wewnetrzny")
xs = state_vec(p=30.0, p_fwd=2.0)
d0 = make_model(dual=True, friction=0.0).derivatives(0.0, xs)
dfr = make_model(dual=True, friction=1e-3).derivatives(0.0, xs)
H0 = IXX_AFT * d0[10] + IXX_FWD * d0[IDX_PFWD]
Hf = IXX_AFT * dfr[10] + IXX_FWD * dfr[IDX_PFWD]
check("suma Ixx_aft*dp + Ixx_fwd*dp_fwd niezalezna od tarcia",
      abs(H0 - Hf) < 1e-12, f"({H0:.3e} vs {Hf:.3e})")
check("tarcie hamuje szybsza sekcje tylna i napedza przednia",
      dfr[10] < d0[10] and dfr[IDX_PFWD] > d0[IDX_PFWD])

# ---------------------------------------------------------------------------
print("\nE. Moment przechylajacy sterowania — rozdzial na sekcje")
SEEN = {}


class StubEffector(Effector):
    """Staly moment: Mx_aft na tyl (M[0]) i Mx_fwd na przod."""
    channels = ("d_pitch", "d_yaw", "d_roll")

    def __init__(self, mx_aft, mx_fwd):
        self.mx_aft, self.mx_fwd = mx_aft, mx_fwd

    def wrench(self, u, fs):
        SEEN["p_fwd"], SEEN["phi_rel"] = fs.p_fwd, fs.phi_rel
        return ControlWrench(M=np.array([self.mx_aft, 0.0, 0.0]), Mx_fwd=self.mx_fwd)


def ctrl(mx_aft, mx_fwd):
    return ControlSystem(actuator=PassthroughActuator(),
                         effectors=[StubEffector(mx_aft, mx_fwd)])


xs = state_vec(p=30.0, p_fwd=4.0, phi_rel=0.9)
base = make_model(dual=True).derivatives(0.0, xs)
dc = make_model(dual=True, control=ctrl(0.02, 0.003)).derivatives(0.0, xs)
check("dual-spin: M[0] sterowania -> tylko sekcja tylna",
      abs(IXX_AFT * (dc[10] - base[10]) - 0.02) < 1e-12)
check("dual-spin: Mx_fwd sterowania -> tylko sekcja przednia",
      abs(IXX_FWD * (dc[IDX_PFWD] - base[IDX_PFWD]) - 0.003) < 1e-12)
check("FlightState dla sterowania zawiera p_fwd i phi_rel",
      abs(SEEN.get("p_fwd", -1) - 4.0) < 1e-12 and abs(SEEN.get("phi_rel", -1) - 0.9) < 1e-12)

xs1 = state_vec(p=30.0, dual=False)
b1 = make_model(dual=False).derivatives(0.0, xs1)
c1 = make_model(dual=False, control=ctrl(0.02, 0.003)).derivatives(0.0, xs1)
check("bez dual-spin: M[0] + Mx_fwd dzialaja na cala bryle",
      abs((IXX_FWD + IXX_AFT) * (c1[10] - b1[10]) - 0.023) < 1e-12)

# ---------------------------------------------------------------------------
print("\nF. Krotka symulacja")
st0 = State6DOF.initial(elevation_deg=80.0, azimuth_deg=0.0, speed_0=250.0)
res = run_simulation_6dof(make_model(dual=True, friction=2e-5), st0,
                          t_max=2.0, dt_output=0.005, z_ground=-1e9)
integ = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(res.t)
                                         * ((res.p_fwd - res.p)[1:] + (res.p_fwd - res.p)[:-1]))])
err = np.max(np.abs(res.phi_rel - integ))
check("phi_rel(t) = calka (p_fwd - p)", res.status == "ok" and err < 1e-2 * max(1.0, np.max(np.abs(integ))),
      f"(blad {err:.3e} rad)")
check("sekcja tylna rozkreca sie, przednia wolniej (tarcie lozyska)",
      res.p[-1] > 0.5 and abs(res.p_fwd[-1]) < res.p[-1])

act = SecondOrderActuator(n_channels=3, wn=60.0, zeta=0.7)
cs = ControlSystem(StepCommander(0.2, 3.0, "d_pitch", duration_s=1.0), act,
                   [StubEffector(0.0, 0.0)])
res2 = run_simulation_6dof(make_model(dual=True, control=cs), st0,
                           t_max=1.0, dt_output=0.01, z_ground=-1e9)
check("dual-spin + serwo 2. rzedu: wychylenie czytane z indeksu 16",
      res2.status == "ok" and abs(res2.d_pitch_act[-1] - 3.0) < 0.05,
      f"(d_pitch_act={res2.d_pitch_act[-1]:.3f})")

# ---------------------------------------------------------------------------
print("\nG. Wlasne charakterystyki roll glowicy")
from forces.force_model6 import CLL_CANT_CAL_SCALE


def dpf(p_fwd, p=0.0, **fwd):
    return make_model(dual=True, fwd_kw=fwd).derivatives(
        0.0, state_vec(p=p, p_fwd=p_fwd))[IDX_PFWD]


d0, d1, d2 = dpf(20.0), dpf(20.0, roll_damping_fraction=0.1), dpf(20.0, roll_damping_fraction=0.2)
check("tlumienie glowicy: przeciwne do p_fwd i liniowe w ulamku",
      d1 < d0 and abs((d2 - d0) - 2.0 * (d1 - d0)) < 1e-9 * abs(d1 - d0))
check("bezwzgledne Clp ma pierwszenstwo przed ulamkiem",
      abs(dpf(20.0, Clp=-0.5, roll_damping_fraction=0.9) - dpf(20.0, Clp=-0.5)) < 1e-12)

# moment zaklinowania rakiety z rownania tylu (p = p_fwd = 0, bez tarcia i sterowania)
x0 = state_vec(p=0.0, p_fwd=0.0)
M_cant = IXX_AFT * make_model(dual=True).derivatives(0.0, x0)[10]
M_f = IXX_FWD * make_model(dual=True, fwd_kw={"roll_drive_fraction": 0.05}).derivatives(0.0, x0)[IDX_PFWD]
check("niesymetria montazu: moment glowicy = 5% momentu zaklinowania rakiety",
      abs(M_cant) > 0 and abs(M_f - 0.05 * M_cant) < 1e-12 * abs(M_cant), f"({M_f:.3e} vs {0.05*M_cant:.3e})")
M_n = IXX_FWD * make_model(dual=True, fwd_kw={"roll_drive_fraction": -0.05}).derivatives(0.0, x0)[IDX_PFWD]
check("ujemny ulamek -> moment przeciwny do napedu tylu", abs(M_n + M_f) < 1e-12)
qSd = M_cant / (0.004 * CLL_CANT_CAL_SCALE)        # CLL_table = 0.004 w make_model
M_c = IXX_FWD * make_model(dual=True, fwd_kw={"Cl0": 0.002}).derivatives(0.0, x0)[IDX_PFWD]
check("staly Cl0 glowicy: moment = Cl0 * q*S*d", abs(M_c - 0.002 * qSd) < 1e-9 * abs(M_c))
check("bez ustawien glowicy: brak wlasnych momentow (jak wczesniej)",
      abs(make_model(dual=True).derivatives(0.0, x0)[IDX_PFWD]) < 1e-15)

# ---------------------------------------------------------------------------
print("\n" + "=" * 68)
total = PASS + FAIL
print(f"  Wynik: {PASS}/{total} testow zaliczonych")
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
