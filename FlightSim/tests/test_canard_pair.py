"""
tests/test_canard_pair.py
==========================
Dual-spin z PARA canardow na glowicy obracanej silnikiem w lozysku
(control_type: canard_pair). Czesc 1 — konfiguracja i decki DATCOM
(bez uruchamiania DATCOM):

  A) Konfiguracja: typ, para (count 2, mount forward), walidacja
     (forward bez dual-spin, para za lozyskiem, brak sekcji canard_pair,
     zly mode).
  B) Pasywna aerodynamika (deck jak w aero.py) NIE zawiera pary —
     jej caly wplyw liczy efektor sekcji przedniej.
  C) Decki sweepa: para na PHIF = (90+psi, 270+psi), wzorzec wychylen
     (+d, -d) -> sila nosna w jedna strone bez rolla (konwencja DATCOM 3.1.7),
     ogon z zaklinowaniem (tyl wiruje).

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
print("\n" + "=" * 68)
total = PASS + FAIL
print(f"  Wynik: {PASS}/{total} testow zaliczonych")
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
