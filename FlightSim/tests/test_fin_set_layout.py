"""
tests/test_fin_set_layout.py
=============================
Uklad zestawow pletw w decku DATCOM (bez uruchamiania DATCOM):

  A) Kontrola odstepu miedzy zestawami — wymaganie modelu wirow DATCOM
     (podrecznik: >= 4 polrozpietosci za zestawem przednim; DATCOM sam NIE
     zglasza naruszenia). Canardy OK, skrzydla za blisko ogona, nakladanie
     wykrywane, ostrzezenie drukowane raz.
  B) roll_offset — zmienna projektowa obrotu zestawu: domyslnie PHIF bez
     zmian (0/90/180/270), 45 deg -> uklad "X", normalizacja i sortowanie,
     parsowanie z YAML, blokada dla powierzchni sterowych.

Uruchomienie:  python3 tests/test_fin_set_layout.py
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


CFG = ROOT / "configurations"
TMP = Path(tempfile.gettempdir())


def deck_phif(cfg, name):
    """PHIF kazdego $FINSETn z wygenerowanego decka: {n: [katy]}."""
    out = TMP / f"{name}.inp"
    with redirect_stdout(io.StringIO()):
        gen.generate_missile_datcom_input(cfg, out, mach_list=[0.5], alpha_list=[0.0, 2.0])
    txt = out.read_text()
    res, cur = {}, None
    for line in txt.splitlines():
        m = re.search(r"\$FINSET(\d)", line)
        if m:
            cur = int(m.group(1))
        m = re.search(r"PHIF=([\d.,]+)", line)
        if m and cur is not None:
            res[cur] = [float(v) for v in m.group(1).strip(",").split(",")]
    return res


print("=" * 68)
print("TEST UKLADU ZESTAWOW PLETW (odstep, roll_offset)")
print("=" * 68)

cfg_can = load_config(str(CFG / "rocket_70mm_canards.yaml"))
cfg_wing = load_config(str(CFG / "rocket_70mm_wing_control.yaml"))
cfg_tail = load_config(str(CFG / "rocket_70mm_tail_control.yaml"))

# ---------------------------------------------------------------------------
print("\nA. Odstep miedzy zestawami (>= 4 polrozpietosci)")
sp_can = gen.fin_set_spacing(cfg_can)
sp_wing = gen.fin_set_spacing(cfg_wing)
check("canardy -> ogon: odstep wystarczajacy",
      len(sp_can) == 1 and sp_can[0]["ok"], f"({sp_can})")
check("canardy: ~12.7 polrozpietosci (0.95 m / 0.075 m)",
      len(sp_can) == 1 and abs(sp_can[0]["n_semispans"] - 12.67) < 0.1)
check("skrzydla -> ogon: za blisko (~3.1 polrozpietosci)",
      len(sp_wing) == 1 and not sp_wing[0]["ok"]
      and abs(sp_wing[0]["n_semispans"] - 3.12) < 0.1, f"({sp_wing})")
check("ster ogonowy: jeden zestaw -> brak par do sprawdzenia",
      gen.fin_set_spacing(cfg_tail) == [])

cfg_ovl = copy.deepcopy(cfg_wing)
cfg_ovl.fins[0].position = 0.70          # ogon wsuniety pod skrzydlo
sp_ovl = gen.fin_set_spacing(cfg_ovl)
check("nakladanie zestawow wykryte (overlap)",
      len(sp_ovl) == 1 and sp_ovl[0]["overlap"] and not sp_ovl[0]["ok"])

gen._SPACING_WARNED.clear()
buf = io.StringIO()
with redirect_stdout(buf):
    gen._warn_fin_spacing(cfg_wing, include_controls=True)
    gen._warn_fin_spacing(cfg_wing, include_controls=True)   # drugi raz: cisza
check("skrzydla: ostrzezenie drukowane dokladnie raz",
      buf.getvalue().count("OSTRZEZENIE") == 1)
buf = io.StringIO()
with redirect_stdout(buf):
    gen._warn_fin_spacing(cfg_can, include_controls=True)
check("canardy: brak ostrzezenia", "OSTRZEZENIE" not in buf.getvalue())

# ---------------------------------------------------------------------------
print("\nB. roll_offset — obrot zestawu (zmienna projektowa)")
ph = deck_phif(cfg_wing, "layout_default")
check("domyslnie (0): oba zestawy PHIF = 0/90/180/270",
      ph.get(1) == [0, 90, 180, 270] and ph.get(2) == [0, 90, 180, 270], f"({ph})")

cfg_x = copy.deepcopy(cfg_wing)
cfg_x.fins[0].roll_offset = 45.0
ph = deck_phif(cfg_x, "layout_x")
check("ogon roll_offset=45: $FINSET2 PHIF = 45/135/225/315 (uklad X)",
      ph.get(2) == [45, 135, 225, 315], f"({ph.get(2)})")
check("ogon roll_offset=45: ster ($FINSET1) bez zmian",
      ph.get(1) == [0, 90, 180, 270], f"({ph.get(1)})")

cfg_w = copy.deepcopy(cfg_wing)
cfg_w.fins[0].roll_offset = 300.0
ph = deck_phif(cfg_w, "layout_wrap")
check("roll_offset=300: katy znormalizowane do [0,360) i posortowane",
      ph.get(2) == [30, 120, 210, 300], f"({ph.get(2)})")

# parsowanie z YAML + blokada dla powierzchni sterowych
src = (CFG / "rocket_70mm_wing_control.yaml").read_text()
y_ok = TMP / "layout_ok.yaml"
y_ok.write_text(src.replace("    roll_offset:  0.0\n", "    roll_offset:  45.0\n", 1))
check("YAML: fins.roll_offset wczytany",
      load_config(str(y_ok)).fins[0].roll_offset == 45.0)

y_bad = TMP / "layout_bad.yaml"
y_bad.write_text(src.replace("    position: 0.620", "    roll_offset: 45.0\n    position: 0.620", 1))
try:
    load_config(str(y_bad))
    raised = False
except ValueError:
    raised = True
check("YAML: roll_offset != 0 dla powierzchni sterowej -> ValueError", raised)

# ---------------------------------------------------------------------------
print("\n" + "=" * 68)
total = PASS + FAIL
print(f"  Wynik: {PASS}/{total} testow zaliczonych")
print("  STATUS: OK" if FAIL == 0 else f"  STATUS: {FAIL} FAIL")
print("=" * 68)
sys.exit(1 if FAIL else 0)
