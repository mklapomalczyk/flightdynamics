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
print("\n" + "=" * 68)
total = PASS + FAIL
print(f"  Wynik: {PASS}/{total} testow zaliczonych")
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
