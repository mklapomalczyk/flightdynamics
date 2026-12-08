"""
run_screening.py
================
Etap przesiewowy: miara autorytetu sterowania w pochyleniu dla wszystkich
typow sterowania + automatyczny wybor konfiguracji do CFD
(control/screening.py).

Miara: dCm_gw = GWARANTOWANY przyrost wspolczynnika momentu pochylajacego
od sterowania (control/screening.py: guaranteed_pitch_authority): minimum
po alfa (0 i --alpha-eval) i obu kierunkach komendy z najlepszego
dostepnego wychylenia; Mach M, wzgledem xcg_ref, normalizacja jak pasywna
aero (S = pole przekroju, d = srednica):
  * stery DATCOM (canardy, ogon, skrzydla) — |Cm_delta(alfa)| * delta_max,
  * ruchomy nos — d_pitch = max (metoda uproszczona, pasmo po carryover),
  * hamulce — panel gorny/dolny, najlepsze wysuniecie 10..max (metoda
    uproszczona, pasmo po parametrach niepewnosci).
Dopuszczalnosc: zapas statecznosci statycznej (konfiguracja pasywna,
alfa <= 4 deg) >= --min-sm kalibrow; dla nosa i hamulcow — konfiguracja
bazowa (schowane / niewychylone).

Uzycie:
  python run_screening.py                  # Mach 0.8, delta_max 10 deg
  python run_screening.py --mach 0.5 --delta-max 8 --contrast
  python run_screening.py --save-tables    # zapisuje nominalne tablice
                                           # nosa i hamulcow (.npz) w datcom_runs/
"""

import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from control.aerobrakes import (AEROBRAKE_PARAM_NOMINAL, AEROBRAKE_PARAM_RANGES,
                                aerobrake_effector, screening_aerobrake_table)
from control.datcom_control import build_control_derivatives
from control.movable_nose import (NOSE_PARAM_NOMINAL, NOSE_PARAM_RANGES, movable_nose_effector,
                                  screening_nose_table)
from control.increment_table import resolve_table_path
from control.screening import (format_selection, guaranteed_pitch_authority,
                               screen_low_fidelity, screen_point, select_for_cfd)
from datcom_io.config_reader import load_config
from datcom_io.missile_datcom_reader import parse_missile_datcom_cases

CONF = ROOT / "configurations"
SWEEP = [-10., -8., -6., -4., -2., 0., 2., 4., 6., 8., 10.]
DATCOM_CASES = (("rocket_70mm_canards", "canards"), ("rocket_70mm_tail_control", "tail"),
                ("rocket_70mm_wing_control", "wing"))


def static_margin(out_path, mach) -> float:
    """Zapas statecznosci [kal] z przypadku bazowego DATCOM (alfa <= 4 deg)."""
    with redirect_stdout(io.StringIO()):
        r = parse_missile_datcom_cases(out_path)[0].get_case(mach)
    m = np.abs(r.alpha) <= 4.0
    a = np.radians(r.alpha[m])
    return float(-np.polyfit(a, r.CM[m], 1)[0] / np.polyfit(a, r.CN[m], 1)[0])


def datcom_entry(case, ctype, mach, delta_max, alphas, min_sm):
    d = ROOT / "datcom_runs" / case
    outs = [d / f"datcom_ctrl_{c}.out" for c in ("d_pitch", "d_yaw", "d_roll")]
    if not all(o.exists() for o in outs):
        print(f"[screening] pomijam {case}: brak datcom_ctrl_*.out")
        return None
    with redirect_stdout(io.StringIO()):
        tab = build_control_derivatives(outs, sweep_deg=SWEEP, linear_range_deg=6.0, verbose=False)
    cms = [tab.interp(np.radians(a), mach)["Cm_delta"] for a in alphas]
    return screen_point(case, ctype, min(abs(c) for c in cms) * np.radians(delta_max),
                        note="Cm_delta(alfa) = " + ", ".join(f"{c:.2f}" for c in cms) + "/rad",
                        static_margin=static_margin(outs[0], mach), min_static_margin=min_sm)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mach", type=float, default=0.8)
    ap.add_argument("--delta-max", type=float, default=10.0, help="wychylenie sterow DATCOM [deg]")
    ap.add_argument("--alpha-eval", type=float, default=6.0, help="drugi punkt alfa miary [deg]")
    ap.add_argument("--min-sm", type=float, default=0.5, help="minimalny zapas statecznosci [kal]")
    ap.add_argument("--n-reference", type=int, default=1)
    ap.add_argument("--contrast", action="store_true", help="dodaj najslabsza konfiguracje DATCOM")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--save-tables", action="store_true")
    a = ap.parse_args()

    alphas = (0.0, a.alpha_eval)
    sm_base = static_margin(ROOT / "datcom_runs" / "rocket_70mm_baseline" / "datcom.out", a.mach)
    entries = []
    for case, ctype in DATCOM_CASES:
        e = datcom_entry(case, ctype, a.mach, a.delta_max, alphas, a.min_sm)
        if e is not None:
            entries.append(e)

    with redirect_stdout(io.StringIO()):
        cfg_n = load_config(str(CONF / "rocket_70mm_movable_nose.yaml"))
        cfg_b = load_config(str(CONF / "rocket_70mm_aerobrakes.yaml"))
    geom = SimpleNamespace(S_ref=np.pi * cfg_n.body.diameter ** 2 / 4, d_ref=cfg_n.body.diameter)

    dn = cfg_n.movable_nose.max_deflection_deg
    nose_metric = lambda T: guaranteed_pitch_authority(
        movable_nose_effector(T, geom, cfg_n), lambda d: [d, 0.0], [dn], alphas,
        mach=a.mach, xcg=cfg_n.mass.xcg_ref)
    entries.append(screen_low_fidelity(
        "rocket_70mm_movable_nose", "movable_nose",
        lambda **p: screening_nose_table(cfg_n, step_deg=dn / 2, **p), nose_metric,
        NOSE_PARAM_RANGES, NOSE_PARAM_NOMINAL, note=f"d_pitch = +/-{dn:g} deg",
        static_margin=sm_base, min_static_margin=a.min_sm))

    ab = cfg_b.aerobrakes
    db = np.arange(10.0, ab.max_deployment_deg + 1e-9, 10.0)
    if ab.command_mode == "mixed":
        cmd_b = lambda d: [d, 0.0, 0.0]
    else:   # panel najblizej gory (d > 0) albo dolu (d < 0)
        from control.aerobrakes import panel_angles_deg
        phi = panel_angles_deg(ab)
        i_top = int(np.argmin(np.abs((phi + 180) % 360 - 180)))
        i_bot = int(np.argmin(np.abs(phi - 180)))

        def cmd_b(d):
            u = [0.0] * ab.n_panels
            u[i_top if d > 0 else i_bot] = abs(d)
            return u
    brake_metric = lambda T: guaranteed_pitch_authority(
        aerobrake_effector(T, geom, cfg_b), cmd_b, db, alphas, mach=a.mach,
        xcg=cfg_b.mass.xcg_ref)
    entries.append(screen_low_fidelity(
        "rocket_70mm_aerobrakes", "aerobrakes",
        lambda **p: screening_aerobrake_table(cfg_b, **p), brake_metric,
        AEROBRAKE_PARAM_RANGES, AEROBRAKE_PARAM_NOMINAL,
        note="panel gorny/dolny, najlepsze wysuniecie", static_margin=sm_base,
        min_static_margin=a.min_sm))

    sel = select_for_cfd(entries, n_reference=a.n_reference, include_contrast=a.contrast,
                         include_baseline=not a.no_baseline)
    print(f"ETAP PRZESIEWOWY — gwarantowany autorytet pitch, Mach {a.mach}, alfa "
          f"{alphas}, stery DATCOM {a.delta_max:g} deg, min. zapas {a.min_sm:g} kal\n")
    print(format_selection(entries, sel, metric_name="dCm_gw"))
    print("\nUwagi:")
    for e in entries:
        if e.note:
            print(f"  {e.name}: {e.note}")
        if e.corners:
            worst = min(e.corners, key=lambda c: c[1])
            best = max(e.corners, key=lambda c: c[1])
            print(f"    min przy {worst[0]}, max przy {best[0]}")

    if a.save_tables:
        for cfg, T, name, field in (
                (cfg_n, screening_nose_table(cfg_n), "nose_increments.npz", cfg_n.movable_nose),
                (cfg_b, screening_aerobrake_table(cfg_b), "aerobrake_panel.npz", cfg_b.aerobrakes)):
            p = T.save(resolve_table_path(cfg, field.aero_table, name))
            print(f"[screening] zapisano {p} ({T.source})")


if __name__ == "__main__":
    main()
