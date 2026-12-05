"""
tests/test_canard_pair.py
==========================
Dual-spin z PARA canardow na glowicy obracanej silnikiem w lozysku
(control_type: canard_pair).

Czesc 1 — konfiguracja i decki DATCOM (bez uruchamiania DATCOM):

  A) Konfiguracja: typ, para (count 2, mount forward), walidacja
     (forward bez dual-spin, para za lozyskiem, brak sekcji canard_pair,
     zly mode).
  B) Pasywna aerodynamika (deck jak w aero.py) NIE zawiera pary —
     jej caly wplyw liczy efektor sekcji przedniej.
  C) Decki sweepa: para na PHIF = (90+psi, 270+psi), wzorzec wychylen
     (+d, -d) -> sila nosna w jedna strone bez rolla (konwencja DATCOM 3.1.7),
     ogon z zaklinowaniem (tyl wiruje).

Czesc 2 — tablica pary i efektor na wynikach DATCOM (gdy sa pliki .out):

  D) PairAeroTable odtwarza przyrost DATCOM (para - bez pary) w punktach
     siatki, okres 90 deg (symetria 4 pletw ogona) i ciaglosc na granicy.
  E) Czesc pasywna (delta = 0) przy beta = 0 = dane DATCOM; fizyka przy
     slizgu (para krawedzia do przeplywu, lustro wzgledem plaszczyzny pitch,
     okres 180 deg — nie 90 jak czesc sterujaca); obrot calego stanu lotu
     o 90 deg obraca wynik o 90 deg.
  F) CanardPairEffector: baseline ignoruje komende (stale wychylenie),
     advanced przycina do limitu; roll -> sekcja tylna; znaki sil.

Czesc 3 — silnik w lozysku, sterownik kierunku sily, zamknieta petla:

  G) BearingMotorEffector (+T glowica, -T tyl, limit), odniesienie pionowe
     (theta_up = -roll, rzut = cos elewacji), znaki regulatora PD i tryb
     przy osi bliskiej pionu; zamknieta petla 6DOF z para POMNIEJSZONA
     syntetycznie (x0.3 — pelna para z konfiguracji prawie zeruje zapas
     statecznosci, patrz komunikat w tescie): sila w zadanym kierunku
     wzgledem pionu, glowica trzyma kat, tyl nadal wiruje.
  H) Regulator PID glowicy: wzmocnienia z rozmieszczenia biegunow, anti-
     windup, wygaszanie calki bez komendy, stan calki w wektorze solvera
     PRZED stanami serw; w zamknietej petli z niesymetria montazu glowicy
     PID trzyma kat (calka = oszacowanie momentu niesymetrii), PD ma uchyb
     ustalony.

Uruchomienie:  python3 tests/test_canard_pair.py
"""

import copy
import io
import re
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import datcom_io.missile_datcom_generator as gen
from control.derivatives import PAIR_PATTERNS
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


CFG = ROOT / "configurations" / "rocket_70mm_dualspin_pair.yaml"
TMP = Path(tempfile.gettempdir())


def deck(cfg, name, **kw):
    out = TMP / f"{name}.inp"
    with redirect_stdout(io.StringIO()):
        gen.generate_missile_datcom_input(cfg, out, mach_list=[0.5], alpha_list=[0.0, 2.0], **kw)
    return out.read_text()


def raises(yaml_text):
    p = TMP / "pair_bad.yaml"
    p.write_text(yaml_text)
    try:
        with redirect_stdout(io.StringIO()):
            load_config(str(p))
    except ValueError:
        return True
    return False


print("=" * 68)
print("TEST DUAL-SPIN Z PARA CANARDOW — konfiguracja i decki DATCOM")
print("=" * 68)

# ---------------------------------------------------------------------------
print("\nA. Konfiguracja")
cfg = load_config(str(CFG))
pair = [cs for cs in cfg.control_surfaces if cs.mount == "forward"]
check("control_type == canard_pair", cfg.control_type == "canard_pair")
check("dokladnie jedna para: count 2, mount forward",
      len(pair) == 1 and pair[0].count == 2)
check("sekcja canard_pair wczytana (baseline, stale wychylenie, limit silnika)",
      cfg.canard_pair is not None and cfg.canard_pair.mode == "baseline"
      and cfg.canard_pair.deflection_deg == 5.0 and cfg.canard_pair.motor_max_torque > 0)
check("para przed lozyskiem",
      pair[0].position + pair[0].root_chord < cfg.dual_spin.bearing_x)

src = CFG.read_text()
check("walidacja: mount forward bez dual-spin -> ValueError",
      raises(src.replace("enabled: true", "enabled: false", 1)))
check("walidacja: para siegajaca za lozysko -> ValueError",
      raises(src.replace("position:   0.150", "position:   0.480", 1)))
check("walidacja: canard_pair bez sekcji canard_pair -> ValueError",
      raises(re.sub(r"\ncanard_pair:\n(  .*\n)+", "\n", src)))
check("walidacja: nieznany mode -> ValueError",
      raises(src.replace("mode:               baseline", "mode:               turbo", 1)))
check("walidacja: mount spoza (body, forward) -> ValueError",
      raises(src.replace("mount:      forward", "mount:      nose", 1)))

# ---------------------------------------------------------------------------
print("\nB. Pasywna aerodynamika bez pary")
txt = deck(cfg, "pair_passive")
check("deck pasywny: tylko ogon ($FINSET1 = stateczniki, brak $FINSET2)",
      "$FINSET1 XLE=1.1600" in txt and "$FINSET2" not in txt)
sets, _ = gen._effective_fin_sets(cfg)
check("_effective_fin_sets domyslnie pomija zestawy mount: forward",
      [f.name for f, _ in sets] == ["main_fins"])
sets_f, idx_f = gen._effective_fin_sets(cfg, include_forward=True)
check("include_forward=True: para jako $FINSET1 (sterowy), ogon $FINSET2",
      [f.name for f, _ in sets_f] == ["canard_pair", "main_fins"] and idx_f == [1])
sp = gen.fin_set_spacing(cfg, include_forward=True)
check("odstep para -> ogon wystarczajacy dla modelu wirow DATCOM",
      len(sp) == 1 and sp[0]["ok"], f"({sp})")

# ---------------------------------------------------------------------------
print("\nC. Decki sweepa pary")
for psi in (0.0, 30.0, 75.0):
    c = copy.deepcopy(cfg)
    [cs for cs in c.control_surfaces if cs.mount == "forward"][0].roll_offset = psi
    cases = [{"label": f"D_LIFT DELTA={d:+.1f}",
              "delta": {1: [k * d for k in PAIR_PATTERNS["d_lift"]]}} for d in (-4.0, 4.0)]
    t = deck(c, f"pair_psi{int(psi)}", delta_cases=cases, include_forward=True)
    phif = re.search(r"\$FINSET1.*?PHIF=([\d.,]+)", t, re.S).group(1).strip(",").split(",")
    check(f"psi={psi:.0f}: PHIF pary = ({90+psi:.0f}, {270+psi:.0f})",
          [float(v) for v in phif] == [90.0 + psi, 270.0 + psi], f"({phif})")
    m = re.search(r"CASEID D_LIFT DELTA=\+4\.0.*?DELTA1=([-\d.,]+).*?DELTA2=([-\d.,]+)", t, re.S)
    d1 = [float(v) for v in m.group(1).strip(",").split(",")]
    d2 = [float(v) for v in m.group(2).strip(",").split(",")]
    check(f"psi={psi:.0f}: d_lift=+4 -> DELTA pary (+4, -4), ogon = zaklinowanie 1.2",
          d1 == [4.0, -4.0] and d2 == [1.2] * 4, f"({d1}, {d2})")

# ---------------------------------------------------------------------------
RUN = ROOT / "datcom_runs" / "rocket_70mm_dualspin_pair"
if not (RUN / "datcom_nopair.out").exists():
    print("\n  [SKIP] czesc 2 — brak wynikow DATCOM (run_control_datcom.py pair --run)")
else:
    import numpy as np
    from control.canard_pair import (CanardPairEffector, build_pair_table,
                                     rotate_coeffs)
    from control.types import FlightState
    from datcom_io.missile_datcom_reader import parse_missile_datcom_cases

    with redirect_stdout(io.StringIO()):
        T = build_pair_table(RUN)
        nop = parse_missile_datcom_cases(RUN / "datcom_nopair.out")[0]

    def datcom_delta(psi, d, M, a0=0.0):
        with redirect_stdout(io.StringIO()):
            gs = parse_missile_datcom_cases(RUN / f"datcom_pair_psi{psi:02d}.out")
        g = gs[0] if d == 0 else [x for x in gs[1:] if f"DELTA={d:+.1f}" in x.cases[0].case_label][0]
        c, b = g.get_case(M), nop.get_case(M)
        at = lambda cc, k: float(np.interp(a0, np.asarray(cc.alpha, float), np.asarray(getattr(cc, k), float)))
        return {k: at(c, k) - at(b, k) for k in ("CN", "CY", "CM", "CLN", "CLL")}

    def close(c1, c2, tol=2e-3, keys=("CN", "CY", "CM", "CLN")):
        return all(abs(c1[k] - c2[k]) <= tol * max(1.0, abs(c2[k])) for k in keys)

    print("\nD. PairAeroTable — zgodnosc z DATCOM i okresowosc")
    check("siatka psi 0..90 (90 = obrocone 0), wychylenia -10..+10",
          T.psi_deg[0] == 0 and T.psi_deg[-1] == 90 and T.delta_deg[0] == -10 and T.delta_deg[-1] == 10)
    check("siatka czesci pasywnej 0..180 (okres 180, lustro)",
          T.psi_pas_deg[0] == 0 and T.psi_pas_deg[-1] == 180)
    ok = True
    for psi in (0, 15, 30, 45, 60, 75):
        d = datcom_delta(psi, 10.0, 0.8)
        b = datcom_delta(psi, 0, 0.8)
        ref = {k: d[k] - b[k] for k in d}
        ok &= close(T.control_coeffs(0.8, np.radians(psi), 10.0), ref)
    check("czesc sterujaca = DATCOM (para - bez pary) dla psi 0..75, M0.8, delta=10", ok)
    ok = True
    for psi in (15.0, 30.0, 60.0):
        ok &= close(T.control_coeffs(0.4, np.radians(90 + psi), 10.0),
                    rotate_coeffs(T.control_coeffs(0.4, np.radians(psi), 10.0), np.radians(90)), tol=1e-9)
        ok &= close(T.control_coeffs(0.4, np.radians(psi - 180), 10.0),
                    rotate_coeffs(T.control_coeffs(0.4, np.radians(psi), 10.0), np.radians(-180)), tol=1e-9)
    check("okres 90 deg: phi_rel = k*90 + psi -> wynik obrocony o k*90", ok)
    a = T.control_coeffs(0.4, np.radians(89.99), 10.0); b = T.control_coeffs(0.4, np.radians(90.01), 10.0)
    check("ciaglosc na granicy 90 deg", close(a, b, tol=2e-3))

    print("\nE. Czesc pasywna (delta = 0)")
    ok = True
    for psi in (0, 45):
        ok &= close(T.passive_coeffs(0.4, np.radians(4.0), 0.0, np.radians(psi)),
                    datcom_delta(psi, 0, 0.4, a0=4.0))
    check("beta = 0: przyrost od pary przy alpha=4 = DATCOM (psi 0 i 45)", ok)

    def fstate(alpha_deg=0.0, beta_deg=0.0, phi_deg=0.0, mach=0.8, q=1.0e4):
        return FlightState(t=0.0, alpha=np.radians(alpha_deg), beta=np.radians(beta_deg),
                           mach=mach, q_dyn=q, speed=270.0, phi_rel=np.radians(phi_deg))

    E = CanardPairEffector(T, S_ref=np.pi * 0.07**2 / 4, d_ref=0.070,
                           mode="baseline", fixed_deflection_deg=5.0)
    # Fizyka czesci pasywnej przy slizgu (okres 180 deg + lustro, NIE okres 90):
    face = E.table.passive_coeffs(0.8, np.radians(4.0), 0.0, 0.0)
    vb = E.table.passive_coeffs(0.8, np.radians(4.0), -np.pi / 2, np.pi / 2)   # pionowa, beta>0
    edge = E.table.passive_coeffs(0.8, np.radians(4.0), -np.pi / 2, 0.0)       # pozioma, beta>0
    check("para pionowa przy beta>0: sila przeciw slizgowi i destabilizacja (CY<0, CLN<0)",
          vb["CY"] < 0 and vb["CLN"] < 0 and abs(vb["CY"] + face["CN"]) < 1e-9)
    check("para pozioma przy slizgu = krawedzia do przeplywu: < 15% sily czolowej",
          abs(edge["CY"]) < 0.15 * face["CN"] and abs(edge["CN"]) < 1e-9)
    m1 = E.table.passive_coeffs(0.8, np.radians(4.0), 0.0, np.radians(30.0))
    m2 = E.table.passive_coeffs(0.8, np.radians(4.0), 0.0, np.radians(-30.0))
    check("lustro wzgledem plaszczyzny pitch: psi -> -psi zmienia znak CY, CLN",
          abs(m1["CN"] - m2["CN"]) < 1e-9 and abs(m1["CY"] + m2["CY"]) < 1e-9
          and abs(m1["CLN"] + m2["CLN"]) < 1e-9)
    c1 = E.coeffs(fstate(alpha_deg=4.0, phi_deg=15.0), 5.0)
    c2 = E.coeffs(fstate(beta_deg=-4.0, phi_deg=105.0), 5.0)    # przeplyw i para obrocone o +90
    check("obrot stanu lotu (alpha->beta) i pary o 90 deg obraca wynik o 90 deg",
          close(c2, rotate_coeffs(c1, np.radians(90.0)), tol=1e-3))

    print("\nF. CanardPairEffector")
    w1 = E.wrench(np.array([0.0]), fstate(phi_deg=0.0))
    w2 = E.wrench(np.array([8.0]), fstate(phi_deg=0.0))
    check("baseline: stale wychylenie 5 deg niezaleznie od komendy",
          np.allclose(w1.M, w2.M) and w1.diag["d_lift_act"] == 5.0)
    check("delta>0 przy phi_rel=0: sila do gory (Fz<0) i nos do gory (My>0)",
          w1.F[2] < 0 and w1.M[1] > 0)
    check("roll pary -> sekcja tylna (M[0]); glowica bez rolla (Mx_fwd=0)",
          w1.Mx_fwd == 0.0 and abs(w1.M[0]) > 0)
    Ea = CanardPairEffector(T, S_ref=np.pi * 0.07**2 / 4, d_ref=0.070, mode="advanced",
                            max_deflection_deg=10.0)
    check("advanced: wychylenie z komendy, przyciete do limitu",
          Ea.deflection(np.array([4.0])) == 4.0 and Ea.deflection(np.array([25.0])) == 10.0)
    check("brak q_dyn -> zerowy wrench", np.allclose(E.wrench(np.array([0.0]), fstate(q=0.0)).M, 0))
    try:
        CanardPairEffector(T, S_ref=0.00385, d_ref=1.285)
        bad = False
    except ValueError:
        bad = True
    check("LREF tablicy != d_ref modelu -> ValueError", bad)

# ---------------------------------------------------------------------------
print("\nG. Silnik w lozysku, sterownik kierunku sily")
import numpy as np
from types import SimpleNamespace
from control.canard_pair import (BearingMotorEffector, ForceDirectionCommander,
                                 vertical_reference)
from control.types import FlightState as _FS
from core.state6 import State6DOF

mot = BearingMotorEffector(max_torque=0.2, channel_index=1)
w = mot.wrench(np.array([0.0, 0.15]), _FS(t=0.0))
check("silnik: +T na glowice (Mx_fwd), -T reakcja na tyl (M[0])",
      w.Mx_fwd == 0.15 and w.M[0] == -0.15 and w.M[1] == 0 and w.M[2] == 0)
check("silnik: limit momentu", mot.torque(np.array([0.0, 5.0])) == 0.2
      and mot.torque(np.array([0.0, -5.0])) == -0.2)

ok = True
for r0 in (0.0, 30.0, -60.0):
    st = State6DOF.initial(elevation_deg=70.0, azimuth_deg=0.0, speed_0=100.0, roll_0=r0)
    th, sv = vertical_reference(SimpleNamespace(quat=tuple(st.quat)))
    ok &= abs(np.degrees(th) + r0) < 1e-6 and abs(sv - np.cos(np.radians(70.0))) < 1e-9
check("odniesienie pionowe: theta_up = -przechylenie ciala, rzut = cos(elewacji)", ok)

cmd = ForceDirectionCommander(gamma_deg=30.0, ixx_fwd=0.0005, bandwidth_hz=5.0)
q0 = tuple(State6DOF.initial(elevation_deg=70.0, azimuth_deg=0.0, speed_0=100.0).quat)
T_e = cmd.command(_FS(t=0.0, quat=q0, phi_rel=0.0)).u[1]
T_d = cmd.command(_FS(t=0.0, quat=q0, phi_rel=np.radians(30.0), p_fwd=2.0)).u[1]
check("PD: glowica za katem zadanym -> T>0 (Kp*e); na kacie, wiruje +p_fwd -> T<0",
      T_e > 0 and abs(T_e - cmd.kp * np.radians(30.0)) < 1e-9 and T_d < 0)
cmd_free = ForceDirectionCommander(gamma_deg=lambda t: None if t < 3.0 else 90.0,
                                   ixx_fwd=0.0005, bandwidth_hz=5.0)
T_free = cmd_free.command(_FS(t=1.0, quat=q0, phi_rel=0.7, p_fwd=3.0)).u[1]
T_on = cmd_free.command(_FS(t=4.0, quat=q0, phi_rel=0.7, p_fwd=3.0)).u[1]
check("brak komendy (gamma None): silnik bez momentu -> glowica swobodna; po komendzie steruje",
      T_free == 0.0 and T_on != 0.0)
qv = tuple(State6DOF.initial(elevation_deg=89.5, azimuth_deg=0.0, speed_0=100.0).quat)
T_v = cmd.command(_FS(t=0.0, quat=qv, phi_rel=2.0, p_fwd=1.0)).u[1]
check("os blisko pionu: tylko tlumienie obrotu glowicy (T = -Kd*p_fwd)",
      abs(T_v + cmd.kd * 1.0) < 1e-12)

# --- zamknieta petla 6DOF ---------------------------------------------------
try:
    with redirect_stdout(io.StringIO()):
        from aero import get_aero_model
        AERO = get_aero_model("rocket_70mm_cant12", method="missile_datcom", force_rerun=False)
except Exception as exc:                                  # brak cache aero
    AERO = None
    print(f"  [SKIP] zamknieta petla — brak aero rocket_70mm_cant12 ({type(exc).__name__})")
if AERO is not None and (RUN / "datcom_nopair.out").exists():
    from control.canard_pair import PairAeroTable, build_canard_pair_control, _wrap
    from core.solver6 import run_simulation_6dof
    from forces.force_model6 import ForceModel6DOF, PropulsionConfig6DOF, RocketGeometry6DOF
    from models.atmosphere import create_atmosphere
    from models.gravity import create_gravity
    from models.launcher import LauncherConfig
    from models.mass6 import ConstantIxx, MassModel6DOF

    GEOM = RocketGeometry6DOF.from_diameter(0.070, xcp=0.95)
    # Para pomniejszona x0.3 (jak mniejsze canardy): PELNA para z tej konfiguracji
    # ustawiona czolowo do przeplywu obniza Cm_alpha z ok. -59 do ok. -5 /rad
    # (DATCOM) — przy glowicy nieruchomej w przestrzeni rakieta ustala sie na
    # kilku stopniach alfa, a od 1 deg wychylenia koziolkuje. To cecha projektu,
    # nie modelu; test sprawdza lancuch sterowania na stabilnym platowcu.
    TS = PairAeroTable(psi_deg=T.psi_deg, alpha_deg=T.alpha_deg, mach=T.mach,
                       delta_deg=T.delta_deg, psi_pas_deg=T.psi_pas_deg,
                       passive={k: 0.3 * v for k, v in T.passive.items()},
                       control={k: 0.3 * v for k, v in T.control.items()},
                       xcg_ref=T.xcg_ref, S_ref=T.S_ref, d_ref=T.d_ref)

    def fly_pair(gamma, head_asym=True):
        # head_asym=False: bez momentu niesymetrii montazu glowicy — testy
        # sledzenia kata sprawdzaja LANCUCH sterowania. Z niesymetria 5% z YAML
        # regulator PD (bez czlonu calkujacego) ma uchyb ustalony
        # ~ M_niesym / Kp, a silnik 0.2 N*m nie trzyma glowicy przy duzym q.
        import copy as _copy
        c = _copy.deepcopy(cfg)
        if not head_asym:
            c.dual_spin.forward.roll_drive_fraction = 0.0
        cs = build_canard_pair_control(c, GEOM, table=TS, gamma_deg=gamma)
        mass = MassModel6DOF(m_full=3.43, m_empty=3.42, t_burn=1.0, xcg_full=0.71,
                             xcg_empty=0.71, Iyy_full=0.532, Iyy_empty=0.532,
                             ixx_model=ConstantIxx(0.0032))
        fm = ForceModel6DOF(atmosphere=create_atmosphere("ISA"), mass_model=mass,
                            aero_model=AERO, gravity=create_gravity("constant"), geometry=GEOM,
                            propulsion=PropulsionConfig6DOF(thrust=0.0),
                            launcher=LauncherConfig(L_rail=0.0),
                            cfg=SimpleNamespace(dual_spin=c.dual_spin), control=cs)
        st = State6DOF.initial(elevation_deg=80.0, azimuth_deg=0.0, speed_0=250.0)
        r = run_simulation_6dof(fm, st, t_max=2.0, dt_output=0.004, z_ground=-1e9)
        if gamma is None:
            return r, np.array([])
        errs = [np.degrees(_wrap(r.phi_rel[i] - vertical_reference(
                    SimpleNamespace(quat=(r.q0[i], r.q1[i], r.q2[i], r.q3[i])))[0]
                    - np.radians(gamma))) for i in np.where(r.t > 0.5)[0]]
        return r, np.array(errs)

    rp, ep = fly_pair(+90.0, head_asym=False)
    rm, em = fly_pair(-90.0, head_asym=False)
    check("zamknieta petla: przebiegi poprawne", rp.status == "ok" and rm.status == "ok")
    check("gamma=+90 (w prawo) -> znoszenie +Y, gamma=-90 -> -Y, symetrycznie",
          rp.y[-1] > 10.0 and rm.y[-1] < -10.0 and abs(rp.y[-1] + rm.y[-1]) < 0.1 * rp.y[-1],
          f"(y = {rp.y[-1]:+.2f} / {rm.y[-1]:+.2f} m)")
    check("glowica trzyma kierunek wzgledem pionu (t>0.5 s: sr |e|<3 deg, max<10 deg)",
          np.mean(np.abs(ep)) < 3.0 and np.max(np.abs(ep)) < 10.0,
          f"(sr={np.mean(np.abs(ep)):.2f}, max={np.max(np.abs(ep)):.2f} deg)")
    check("tyl nadal wiruje (|p_aft| > 8 obr/s), alfa umiarkowane (< 6 deg)",
          abs(np.degrees(rp.p[-1]) / 360) > 8.0 and np.degrees(np.max(np.abs(rp.alpha))) < 6.0)

    # Glowica bez komendy: obraca sie swobodnie pod dzialaniem wlasnych
    # momentow z YAML (niesymetria +5% napedu rakiety, tlumienie 15%) —
    # w te sama strone co tyl, wolniej niz tyl.
    rf, _ = fly_pair(None)
    pa, pf = np.degrees(rf.p[-1]) / 360, np.degrees(rf.p_fwd[-1]) / 360
    check("glowica bez komendy: obraca sie swobodnie, w strone tylu i wolniej",
          rf.status == "ok" and np.sign(pf) == np.sign(pa) and 0.05 * abs(pa) < abs(pf) < abs(pa),
          f"(p_aft={pa:+.2f}, p_fwd={pf:+.2f} obr/s)")

# ---------------------------------------------------------------------------
print("\nH. Regulator PID glowicy")
J, w, z = 0.0005, 2 * np.pi * 5.0, 0.7
pid = ForceDirectionCommander(gamma_deg=30.0, ixx_fwd=J, bandwidth_hz=5.0, zeta=z,
                              torque_limit=1.0)
pd = ForceDirectionCommander(gamma_deg=30.0, ixx_fwd=J, bandwidth_hz=5.0, zeta=z, integral=False)
check("PID: bieguny (s+w)(s^2+2zws+w^2): Kd=J(2z+1)w, Kp=J(2z+1)w^2, Ki=J w^3, 1 stan",
      abs(pid.kd - J * (2*z + 1) * w) < 1e-12 and abs(pid.kp - J * (2*z + 1) * w**2) < 1e-12
      and abs(pid.ki - J * w**3) < 1e-9 and pid.n_states == 1)
check("integral=False: dawny PD (Kp=J w^2, Kd=2zJw), bez stanow",
      pd.n_states == 0 and pd.ki == 0.0 and abs(pd.kp - J * w**2) < 1e-12)
fs30 = _FS(t=0.0, quat=q0, phi_rel=0.0)
T0 = pid.command(fs30).u[1]
T1 = pid.command_state(fs30, np.array([0.02])).u[1]
check("calka dokłada Ki*I do momentu; command() bez stanow = calka 0",
      abs((T1 - T0) - pid.ki * 0.02) < 1e-12 and abs(T0 - pid.command_state(fs30, None).u[1]) < 1e-15)
e30 = np.radians(30.0)
check("dI/dt = uchyb (silnik nienasycony)",
      abs(pid.state_derivatives(_FS(t=0.0, quat=q0, phi_rel=np.radians(29.0)), np.array([0.0]))[0]
          - np.radians(1.0)) < 1e-12)
pid_lo = ForceDirectionCommander(gamma_deg=30.0, ixx_fwd=J, bandwidth_hz=5.0, zeta=z,
                                 torque_limit=0.3)                    # Kp*30deg ~ 0.62 > 0.3
check("anti-windup: nasycony w kierunku uchybu -> calka stoi",
      pid_lo.state_derivatives(fs30, np.array([0.0]))[0] == 0.0
      and pid.state_derivatives(fs30, np.array([0.0]))[0] > 0.0)     # przy 1.0 N*m nienasycony
sat_opp = pid.state_derivatives(_FS(t=0.0, quat=q0, phi_rel=np.radians(29.9)), np.array([-1.0]))[0]
check("anti-windup: nasycony PRZECIWNIE do uchybu -> calka dziala (rozladowanie)", sat_opp > 0.0)
free = ForceDirectionCommander(gamma_deg=None, ixx_fwd=J, reset_tau_s=0.05)
check("brak komendy: calka wygasa (dI/dt = -I/tau)",
      abs(free.state_derivatives(fs30, np.array([0.2]))[0] + 0.2 / 0.05) < 1e-12)
check("os blisko pionu: calka stoi",
      pid.state_derivatives(_FS(t=0.0, quat=qv, phi_rel=2.0), np.array([0.1]))[0] == 0.0)

from control import ControlSystem as _CS, PassthroughActuator as _PT
from control.actuator import SecondOrderActuator as _SO
cs_lay = _CS(pid, _SO(n_channels=2, wn=60.0, zeta=0.7), [BearingMotorEffector(1.0)])
x_lay = np.array([0.0, 1.0, 0.0, 2.0, 0.0])      # [I | d0, d0dot, d1, d1dot]
dl = cs_lay.actuator_derivatives(_FS(t=0.0, quat=q0, phi_rel=np.radians(29.0)), x_lay)
check("uklad stanow sterowania: [calka PID | serwo] — 1 + 4 stany, pochodna calki pierwsza",
      cs_lay.n_states == 5 and len(cs_lay.initial_state()) == 5 and len(dl) == 5
      and abs(dl[0] - np.radians(1.0)) < 1e-12 and abs(dl[1] - 0.0) < 1e-12)

if AERO is not None and (RUN / "datcom_nopair.out").exists():
    def fly_head(integral, t_max=3.0):
        c = copy.deepcopy(cfg)                               # niesymetria glowicy 5% z YAML
        cs = build_canard_pair_control(c, GEOM, table=TS, gamma_deg=90.0, integral=integral)
        mass = MassModel6DOF(m_full=3.43, m_empty=3.42, t_burn=1.0, xcg_full=0.71,
                             xcg_empty=0.71, Iyy_full=0.532, Iyy_empty=0.532,
                             ixx_model=ConstantIxx(0.0032))
        fm = ForceModel6DOF(atmosphere=create_atmosphere("ISA"), mass_model=mass,
                            aero_model=AERO, gravity=create_gravity("constant"), geometry=GEOM,
                            propulsion=PropulsionConfig6DOF(thrust=0.0),
                            launcher=LauncherConfig(L_rail=0.0),
                            cfg=SimpleNamespace(dual_spin=c.dual_spin), control=cs)
        st = State6DOF.initial(elevation_deg=80.0, azimuth_deg=0.0, speed_0=250.0)
        r = run_simulation_6dof(fm, st, t_max=t_max, dt_output=0.004, z_ground=-1e9)
        e = np.array([np.degrees(_wrap(r.phi_rel[i] - vertical_reference(
            SimpleNamespace(quat=(r.q0[i], r.q1[i], r.q2[i], r.q3[i])))[0] - np.radians(90.0)))
            for i in np.where(r.t > 0.5)[0]])
        return r, e, cs

    import copy
    r_pid, e_pid, cs_pid = fly_head(True)
    r_pd, e_pd, _ = fly_head(False)
    check("z niesymetria glowicy: PID trzyma kat (t>0.5 s: sr |e|<3, max<10 deg)",
          r_pid.status == "ok" and np.mean(np.abs(e_pid)) < 3.0 and np.max(np.abs(e_pid)) < 10.0,
          f"(sr={np.mean(np.abs(e_pid)):.2f}, max={np.max(np.abs(e_pid)):.2f} deg)")
    check("z niesymetria glowicy: PD ma uchyb ustalony > 5 deg (potrzeba calki)",
          abs(e_pd[-1]) > 5.0, f"(uchyb koncowy PD = {e_pd[-1]:+.2f} deg)")
    kiI = cs_pid.commander.ki * r_pid.cmd_states[0]
    check("stan calki w wyniku symulacji (cmd_states), Ki*I ~ moment niesymetrii > 0",
          r_pid.cmd_states.shape == (1, len(r_pid.t)) and kiI[-1] > 0.02,
          f"(Ki*I = {kiI[-1]:+.3f} N*m)")

# ---------------------------------------------------------------------------
print("\n" + "=" * 68)
total = PASS + FAIL
print(f"  Wynik: {PASS}/{total} testow zaliczonych")
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
