"""
run_control_comparison.py
=========================
Porownanie WSZYSTKICH systemow sterowania tym samym sygnalem komendy:
"odchyl tor lotu w prawo", kazdy system na swoim pelnym autorytecie.

  canards, wing, tail  — stery aerodynamiczne (pochodne DATCOM), d_yaw = 10 deg
  reaction_jets        — silniki impulsowe (16 x 1 N*s), odpalane jeden po
                         drugim "w prawo" (roll-aware) przez czas komendy;
                         rakieta NIE wiruje, wiec uzyteczne sa tylko silniki
                         z dodatnia skladowa w prawo (do 70 deg od kierunku:
                         7 z 16, ~5 N*s efektywnie). Rakieta wirujaca moglaby
                         uzyc wszystkich 16 (roll-aware czeka na obrot).
  dual_spin            — para canardow na glowicy (tryb advanced): glowica
                         obraca sile w prawo (silnik w lozysku), wychylenie 10 deg
  aerobrakes           — panel prawy wysuniety 90 deg (d_yaw w trybie mixed)
  movable_nose         — nos wychylony 10 deg w prawo

WSPOLNY PLATOWIEC (swiadomie): wszystkie systemy na aerodynamice pasywnej
rocket_70mm_baseline, masa "empty", bez zaklinowania pletw (bez wirowania).
Porownujemy SAMO sterowanie — wplyw powierzchni na platowiec (canardy,
skrzydla i para na glowicy obnizaja zapas statecznosci, patrz
run_screening.py) jest oceniany osobno. Dla dual-spin czesc pasywna pary
(przy wychyleniu 0) jest wyzerowana z tego samego powodu.
Aktuatory idealne (zero_order) — porownanie autorytetu, nie napedow
(--actuators config: aktuatory z konfiguracji, np. hamulce 180 deg/s).

LOT: faza bierna, V0 = 200 m/s, h0 = 1000 m, elewacja 45 deg, start komendy
t_c = 0.2 s. Odniesienie: ten sam lot bez komendy.
Miara: odchylenie kursu Dpsi = roznica azymutu wektora predkosci (uklad
startowy) wzgledem lotu odniesienia, mierzona T_settle = 2 s po koncu
komendy (po wygasnieciu oscylacji). Dodatkowo: zmiana kata toru w pionie
Dgamma, strata predkosci DV, przemieszczenie boczne Dy, max |beta|.

TEST 1 — komenda przez staly czas T (domyslnie 1 s): ile wynosi Dpsi.
TEST 2 — ile czasu trzeba trzymac komende, by Dpsi = cel (domyslnie 2 deg):
         bisekcja po T w (0, T_max]; dla jets po liczbie impulsow (1..16).
         "nieosiagalne" gdy Dpsi(T_max) < cel.
Metody uproszczone (nos, hamulce) liczone tez w narozach parametrow
niepewnosci -> pasmo wyniku.

Uzycie:
  python run_control_comparison.py                       # oba testy
  python run_control_comparison.py --test 1 --t-cmd 0.5
  python run_control_comparison.py --test 2 --target 3 --t-max 8
  python run_control_comparison.py --out /sciezka/wyniki --jobs 4
Wyniki (CSV, wykresy PNG): --out (domyslnie results/control_comparison;
PNG w results/ sa ignorowane przez git, CSV nie — nie commitowac wynikow).
"""

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import io
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
CONF = ROOT / "configurations"
RUNS = ROOT / "datcom_runs"

SYSTEMS = ("canards", "wing", "tail", "reaction_jets", "dual_spin", "aerobrakes", "movable_nose")
LABELS = {"canards": "canardy", "wing": "skrzydla", "tail": "ster ogonowy",
          "reaction_jets": "reaction jets", "dual_spin": "dual-spin (para)",
          "aerobrakes": "hamulce aerod.", "movable_nose": "ruchomy nos"}
SURFACE_CASES = {"canards": "rocket_70mm_canards", "wing": "rocket_70mm_wing_control",
                 "tail": "rocket_70mm_tail_control"}
SWEEP = [-10., -8., -6., -4., -2., 0., 2., 4., 6., 8., 10.]

# Scenariusz (nadpisywany z linii komend w main)
SC = dict(V0=200.0, h0=1000.0, elev=45.0, t_c=0.2, T_cmd=1.0, T_settle=2.0,
          target=2.0, T_max=6.0, delta_max=10.0, actuators="ideal")

_CACHE: dict = {}


# ============================================================================
# Budowanie modelu
# ============================================================================

def _quiet(fn, *a, **k):
    with redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def load_cfg(name):
    from datcom_io.config_reader import load_config
    key = ("cfg", name)
    if key not in _CACHE:
        _CACHE[key] = _quiet(load_config, str(CONF / f"{name}.yaml"))
    return _CACHE[key]


def base_parts():
    """Aerodynamika, geometria i masa wspolnego platowca."""
    if "base" in _CACHE:
        return _CACHE["base"]
    from aero import get_aero_model
    from datcom_io.rocket_builder import build_geometry
    from models.mass6 import ConstantIxx, MassModel6DOF
    cfg = load_cfg("rocket_70mm_baseline")
    aero = copy.deepcopy(_quiet(get_aero_model, "rocket_70mm_baseline", method="missile_datcom",
                                force_rerun=False))
    aero.CLL_table = None                       # bez wirowania od zaklinowania
    aero.Cl0_manufacturing = 0.0
    geom = dataclasses.replace(build_geometry(cfg), cant_angle_rad=0.0)
    e = cfg.mass_model.empty
    mass = MassModel6DOF(m_full=e.mass + 1e-6, m_empty=e.mass, t_burn=1.0,
                         xcg_full=e.xcg, xcg_empty=e.xcg, Iyy_full=e.Iyy, Iyy_empty=e.Iyy,
                         ixx_model=ConstantIxx(e.Ixx))
    _CACHE["base"] = (aero, geom, mass, e)
    return _CACHE["base"]


def force_model(control, ds_cfg=None):
    from forces.force_model6 import ForceModel6DOF, PropulsionConfig6DOF
    from models.atmosphere import create_atmosphere
    from models.gravity import create_gravity
    from models.launcher import LauncherConfig
    aero, geom, mass, _ = base_parts()
    return ForceModel6DOF(atmosphere=create_atmosphere("ISA"), mass_model=mass, aero_model=aero,
                          gravity=create_gravity("constant"), geometry=geom,
                          propulsion=PropulsionConfig6DOF(thrust=0.0),
                          launcher=LauncherConfig(L_rail=0.0), control=control,
                          cfg=SimpleNamespace(dual_spin=ds_cfg) if ds_cfg is not None else None)


def initial_state():
    from core.state6 import State6DOF
    return dataclasses.replace(State6DOF.initial(elevation_deg=SC["elev"], speed_0=SC["V0"]),
                               z=-SC["h0"])


def flight_state0():
    from control.types import FlightState
    _, _, _, e = base_parts()
    return FlightState(t=SC["t_c"], alpha=0.0, beta=0.0, mach=SC["V0"] / 336.4,
                       q_dyn=0.5 * 1.112 * SC["V0"] ** 2, speed=SC["V0"], xcg=e.xcg)


def surface_table(system):
    key = ("surf", system)
    if key not in _CACHE:
        from control.datcom_control import build_control_derivatives
        d = RUNS / SURFACE_CASES[system]
        outs = [d / f"datcom_ctrl_{c}.out" for c in ("d_pitch", "d_yaw", "d_roll")]
        _CACHE[key] = _quiet(build_control_derivatives, outs, sweep_deg=SWEEP,
                             linear_range_deg=6.0, verbose=False)
    return _CACHE[key]


def nose_table(carryover):
    key = ("nose", carryover)
    if key not in _CACHE:
        from control.movable_nose import screening_nose_table
        _CACHE[key] = screening_nose_table(load_cfg("rocket_70mm_movable_nose"),
                                           carryover=carryover)
    return _CACHE[key]


def brake_table(params):
    key = ("brake", tuple(sorted(params.items())))
    if key not in _CACHE:
        from control.aerobrakes import screening_aerobrake_table
        _CACHE[key] = screening_aerobrake_table(load_cfg("rocket_70mm_aerobrakes"), **params)
    return _CACHE[key]


def pair_table():
    if "pair" not in _CACHE:
        from control.canard_pair import PairAeroTable, build_pair_table
        t = build_pair_table(RUNS / "rocket_70mm_dualspin_pair", verbose=False)
        # czesc pasywna pary wyzerowana — porownujemy samo sterowanie
        _CACHE["pair"] = PairAeroTable(
            psi_deg=t.psi_deg, alpha_deg=t.alpha_deg, mach=t.mach, delta_deg=t.delta_deg,
            psi_pas_deg=t.psi_pas_deg, passive={k: 0.0 * v for k, v in t.passive.items()},
            control=t.control, xcg_ref=t.xcg_ref, S_ref=t.S_ref, d_ref=t.d_ref)
    return _CACHE["pair"]


def _actuated(cfg):
    if SC["actuators"] == "ideal" and getattr(cfg, "actuator", None) is not None:
        cfg = copy.deepcopy(cfg)
        cfg.actuator.type = "zero_order"
    return cfg


def make_control(system, T, variant=None):
    """
    (control, ds_cfg) dla komendy "w prawo" przez czas T od t_c.
    variant: parametry metody uproszczonej (nos: carryover; hamulce: dict).
    Dla reaction_jets T oznacza liczbe impulsow, gdy variant == "pulses".
    """
    from control import ControlSystem, StepCommander
    from control.actuator import PassthroughActuator
    t_c, dmax = SC["t_c"], SC["delta_max"]
    _, geom, _, _ = base_parts()
    if system in SURFACE_CASES:
        from control.effectors.aero_surface import AeroSurfaceEffector
        eff = AeroSurfaceEffector(surface_table(system), geom.S_ref, geom.d_ref, name=system)
        # znak d_yaw dajacy moment "nos w prawo" (konwencje sterow przed/za xcg roznia sie)
        sgn = np.sign(eff.wrench(np.array([0.0, 1.0, 0.0]), flight_state0()).M[2]) or 1.0
        cmd = StepCommander(t_c, sgn * dmax, "d_yaw", duration_s=T)
        return ControlSystem(cmd, PassthroughActuator(), [eff]), None
    if system == "movable_nose":
        from control.movable_nose import NOSE_CHANNELS, build_movable_nose_control
        cfg = _actuated(load_cfg("rocket_70mm_movable_nose"))
        k = 0.5 if variant is None else variant
        cmd = StepCommander(t_c, cfg.movable_nose.max_deflection_deg, "d_yaw",
                            channels=NOSE_CHANNELS, duration_s=T)
        return build_movable_nose_control(cfg, geom, cmd, table=nose_table(k)), None
    if system == "aerobrakes":
        from control.aerobrakes import AEROBRAKE_PARAM_NOMINAL, MIXED_CHANNELS, build_aerobrakes_control
        cfg = _actuated(load_cfg("rocket_70mm_aerobrakes"))
        p = AEROBRAKE_PARAM_NOMINAL if variant is None else variant
        cmd = StepCommander(t_c, cfg.aerobrakes.max_deployment_deg, "d_yaw",
                            channels=MIXED_CHANNELS, duration_s=T)
        return build_aerobrakes_control(cfg, geom, cmd, table=brake_table(dict(p))), None
    if system == "dual_spin":
        from control.canard_pair import build_canard_pair_control
        cfg = copy.deepcopy(load_cfg("rocket_70mm_dualspin_pair"))
        cfg.canard_pair.mode = "advanced"
        on = lambda t: t_c <= t < t_c + T
        cs = build_canard_pair_control(
            cfg, geom, table=pair_table(),
            gamma_deg=lambda t: 90.0 if on(t) else None,
            delta_deg=lambda t: cfg.canard_pair.max_deflection_deg if on(t) else 0.0)
        return cs, cfg.dual_spin
    if system == "reaction_jets":
        from control import JetPulseRequest, RollAwareJetCommander, build_reaction_jet_system
        cfg = load_cfg("rocket_70mm_reaction_jets")
        eng = cfg.reaction_jets.engine
        n_max = sum(r.n_engines for r in cfg.reaction_jets.rows)
        # "komenda trzymana przez T" = impulsy jeden po drugim (co czas pracy silnika)
        n = int(T) if variant == "pulses" else max(1, min(n_max, int(round(T / eng.burn_time))))
        # Bez wirowania: tylko silniki do 70 deg od kierunku (bez wymuszonego
        # odpalenia "najblizszego" po czasie oczekiwania — dalby impuls w bok/wstecz).
        cmd = RollAwareJetCommander([JetPulseRequest(t_c, "right", n, eng.burn_time)],
                                    rate_hz=500.0, tolerance_deg=70.0, max_wait_s=None)
        return build_reaction_jet_system(cfg, commander=cmd), None
    raise ValueError(system)


# ============================================================================
# Symulacja i miary
# ============================================================================

def simulate(control, ds_cfg, t_end):
    from core.solver6 import run_simulation_6dof
    return run_simulation_6dof(force_model(control, ds_cfg), initial_state(), t_max=t_end,
                               dt_output=0.005, z_ground=-1e9, max_step=0.01)


def flight_angles(r):
    """Azymut psi i kat toru gamma wektora predkosci w ukladzie startowym [deg]."""
    from core.quaternion import quat_to_dcm
    psi, gam = np.zeros(len(r.t)), np.zeros(len(r.t))
    for i in range(len(r.t)):
        v = quat_to_dcm(np.array([r.q0[i], r.q1[i], r.q2[i], r.q3[i]])).T @ \
            np.array([r.u[i], r.v[i], r.w[i]])
        psi[i] = np.degrees(np.arctan2(v[1], v[0]))
        gam[i] = np.degrees(np.arctan2(-v[2], np.hypot(v[0], v[1])))
    return psi, gam


def reference():
    if "ref" not in _CACHE:
        t_end = SC["t_c"] + max(SC["T_max"], SC["T_cmd"]) + SC["T_settle"] + 0.5
        r = simulate(None, None, t_end)
        psi, gam = flight_angles(r)
        _CACHE["ref"] = dict(t=r.t, psi=psi, gam=gam, speed=r.speed, y=r.y)
    return _CACHE["ref"]


def deviations(r):
    ref = reference()
    psi, gam = flight_angles(r)
    f = lambda key: np.interp(r.t, ref["t"], ref[key])
    return dict(t=r.t, dpsi=psi - f("psi"), dgam=gam - f("gam"), dV=r.speed - f("speed"),
                dy=r.y - f("y"), beta=np.degrees(r.beta), alpha=np.degrees(r.alpha))


def run_one(system, T, variant=None, keep_series=False):
    """Jeden przebieg: komenda przez T, pomiar T_settle po koncu komendy."""
    control, ds = make_control(system, T, variant)
    t_cmd_end = SC["t_c"] + (T if variant != "pulses" else 0.0)
    if system == "reaction_jets":
        n_ev = None
    r = simulate(control, ds, t_cmd_end + SC["T_settle"] if variant != "pulses"
                 else SC["t_c"] + 0.2 + SC["T_settle"])
    d = deviations(r)
    i = len(r.t) - 1
    out = dict(system=system, T=T, variant=str(variant), status=r.status,
               dpsi=float(d["dpsi"][i]), dgam=float(d["dgam"][i]), dV=float(d["dV"][i]),
               dy=float(d["dy"][i]), beta_max=float(np.max(np.abs(d["beta"]))))
    if system == "reaction_jets":
        fired = [e for e in r.jet_events if e.status == "fired"]
        out["n_fired"] = len(fired)
        out["jet_span"] = (max(e.t_end for e in fired) - min(e.t_ign for e in fired)) if fired else 0.0
    if keep_series:
        out["series"] = {k: v for k, v in d.items()}
    return out


def variants(system, extremes=None):
    """Wariant nominalny + narozniki parametrow niepewnosci (metody uproszczone).
    extremes: {system: [wariant_min, wariant_max]} z testu 1 (ogranicza test 2)."""
    if extremes and system in extremes:
        return [None] + extremes[system]
    if system == "movable_nose":
        return [None, 0.0, 1.0]
    if system == "aerobrakes":
        from control.aerobrakes import AEROBRAKE_PARAM_RANGES
        from control.screening import parameter_corners
        return [None] + parameter_corners(AEROBRAKE_PARAM_RANGES)
    return [None]


# ---- TEST 1 ------------------------------------------------------------------
def test1_task(args):
    system, variant = args
    return run_one(system, SC["T_cmd"], variant, keep_series=True)


# ---- TEST 2 ------------------------------------------------------------------
def test2_task(args):
    system, variant = args
    tgt = SC["target"]
    if system == "reaction_jets":
        n_max = sum(r.n_engines for r in load_cfg("rocket_70mm_reaction_jets").reaction_jets.rows)
        top = run_one(system, n_max, "pulses")
        if top["dpsi"] < tgt:
            return dict(system=system, variant=str(variant), reachable=False, T=np.nan,
                        dpsi_at_max=top["dpsi"],
                        note=f"wszystkie uzyteczne silniki ({top['n_fired']} z {n_max}) daja "
                             f"{top['dpsi']:.2f} deg")
        lo, hi, best = 0, n_max, top
        while hi - lo > 1:
            mid = (lo + hi) // 2
            r = run_one(system, mid, "pulses")
            if r["dpsi"] >= tgt:
                hi, best = mid, r
            else:
                lo = mid
        return dict(system=system, variant=str(variant), reachable=True, T=best["jet_span"],
                    n_pulses=hi, dpsi_at_max=top["dpsi"], dV=best["dV"],
                    note=f"{hi} impulsow ({hi * 1.0:.0f} N*s), czas pracy {best['jet_span']:.3f} s")
    top = run_one(system, SC["T_max"], variant)
    if top["status"] != "ok" or top["dpsi"] < tgt:
        return dict(system=system, variant=str(variant), reachable=False, T=np.nan,
                    dpsi_at_max=top["dpsi"],
                    note=f"Dpsi({SC['T_max']:g} s) = {top['dpsi']:.2f} deg, status {top['status']}")
    lo, hi, best = 0.0, SC["T_max"], top
    while hi - lo > 0.01:
        mid = 0.5 * (lo + hi)
        r = run_one(system, mid, variant)
        if r["status"] == "ok" and r["dpsi"] >= tgt:
            hi, best = mid, r
        else:
            lo = mid
    return dict(system=system, variant=str(variant), reachable=True, T=hi,
                dpsi_at_max=top["dpsi"], dV=best["dV"], dgam=best["dgam"],
                note=f"Dpsi = {best['dpsi']:.2f} deg")


def _init_worker(sc):
    SC.update(sc)


def run_pool(fn, tasks, jobs):
    if jobs <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker, initargs=(SC,)) as ex:
        return list(ex.map(fn, tasks))


# ============================================================================
# Raport
# ============================================================================

def band(rows, system, key):
    v = [r[key] for r in rows if r["system"] == system and np.isfinite(r.get(key, np.nan))]
    return (min(v), max(v)) if v else (np.nan, np.nan)


def report_test1(rows, out):
    print(f"\nTEST 1 — komenda 'w prawo' przez {SC['T_cmd']:g} s, pomiar "
          f"{SC['T_settle']:g} s po koncu komendy")
    print(f"{'system':20s} {'Dpsi [deg]':>10s} {'pasmo':>16s} {'Dgam':>7s} {'DV [m/s]':>9s} "
          f"{'Dy [m]':>8s} {'max|b|':>7s}  uwagi")
    nominal = [r for r in rows if r["variant"] == "None"]
    for r in sorted(nominal, key=lambda r: -r["dpsi"]):
        lo, hi = band(rows, r["system"], "dpsi")
        b = f"{lo:6.3f}..{hi:6.3f}" if r["system"] in ("movable_nose", "aerobrakes") else ""
        extra = f"impulsy {r['n_fired']}, {r['jet_span']:.3f} s" if "n_fired" in r else ""
        if r["status"] != "ok":
            extra += f" STATUS {r['status']}"
        print(f"{LABELS[r['system']]:20s} {r['dpsi']:10.3f} {b:>16s} {r['dgam']:7.3f} "
              f"{r['dV']:9.2f} {r['dy']:8.2f} {r['beta_max']:7.2f}  {extra}")
    with open(out / "test1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "variant", "T_cmd_s", "dpsi_deg", "dgam_deg", "dV_ms", "dy_m",
                    "beta_max_deg", "status"])
        for r in rows:
            w.writerow([r["system"], r["variant"], r["T"], r["dpsi"], r["dgam"], r["dV"],
                        r["dy"], r["beta_max"], r["status"]])


def report_test2(rows, out):
    print(f"\nTEST 2 — czas trzymania komendy potrzebny do Dpsi = {SC['target']:g} deg "
          f"(T_max = {SC['T_max']:g} s)")
    print(f"{'system':20s} {'T [s]':>8s} {'pasmo T':>16s}  uwagi")
    nominal = [r for r in rows if r["variant"] == "None"]
    for r in sorted(nominal, key=lambda r: (not r["reachable"], r["T"] if r["reachable"] else 0)):
        sub = [x["T"] for x in rows if x["system"] == r["system"]]
        b = ""
        if r["system"] in ("movable_nose", "aerobrakes"):
            fin = [x for x in sub if np.isfinite(x)]
            nre = sum(not np.isfinite(x) for x in sub)
            b = (f"{min(fin):6.3f}..{max(fin):6.3f}" if fin else "  brak") + (f" ({nre} nieos.)" if nre else "")
        t = f"{r['T']:8.3f}" if r["reachable"] else "   nieos."
        print(f"{LABELS[r['system']]:20s} {t} {b:>16s}  {r['note']}")
    with open(out / "test2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "variant", "reachable", "T_hold_s", "dpsi_at_Tmax_deg", "note"])
        for r in rows:
            w.writerow([r["system"], r["variant"], r["reachable"], r["T"], r["dpsi_at_max"], r["note"]])


def plot_test1(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # paleta kategoryczna (stala kolejnosc, sprawdzona walidatorem CVD)
    colors = dict(zip(SYSTEMS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                "#008a17", "#6a4ce2"]))
    fig, axs = plt.subplots(2, 2, figsize=(14, 8.5))
    for key, ax, ttl, unit in (("dpsi", axs[0, 0], "Odchylenie kursu Dpsi", "deg"),
                               ("dy", axs[0, 1], "Przemieszczenie boczne Dy", "m"),
                               ("beta", axs[1, 0], "Kat slizgu beta", "deg"),
                               ("dV", axs[1, 1], "Strata predkosci DV", "m/s")):
        for s in SYSTEMS:
            rs = [r for r in rows if r["system"] == s]
            nom = [r for r in rs if r["variant"] == "None"]
            if not nom:
                continue
            ser = nom[0]["series"]
            ax.plot(ser["t"], ser[key], color=colors[s], lw=1.6, label=LABELS[s])
            if len(rs) > 1:
                tt = ser["t"]
                vals = np.array([np.interp(tt, r["series"]["t"], r["series"][key]) for r in rs])
                ax.fill_between(tt, vals.min(0), vals.max(0), color=colors[s], alpha=0.15, lw=0)
        ax.axvspan(SC["t_c"], SC["t_c"] + SC["T_cmd"], color="0.92", zorder=0)
        if key == "dpsi":   # etykiety bezposrednie na koncach (kolor nie jedyna identyfikacja)
            ends = sorted(((r["series"]["dpsi"][-1], r["system"]) for r in rows
                           if r["variant"] == "None"), reverse=True)
            ymin, ymax = min(e[0] for e in ends), max(e[0] for e in ends)
            gap, last = 0.045 * (ymax - ymin + 1e-9), None
            for v, sname in ends:
                y = v if last is None else min(v, last - gap)
                last = y
                ax.annotate(f"{LABELS[sname]} {v:.2f}", (ax.get_xlim()[1], y), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=7, color="0.2",
                            annotation_clip=False)
        ax.set_title(ttl)
        ax.set_xlabel("t [s]")
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(f"TEST 1: komenda 'w prawo' przez {SC['T_cmd']:g} s (szare pole), "
                 f"V0 {SC['V0']:g} m/s, h {SC['h0']:g} m; pasma = parametry niepewnosci "
                 f"metod uproszczonych", fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.97, 1))
    fig.savefig(out / "test1_time_histories.png", dpi=150)
    plt.close(fig)


def plot_test2(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nominal = [r for r in rows if r["variant"] == "None"]
    nominal.sort(key=lambda r: r["T"] if r["reachable"] else np.inf)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, r in enumerate(nominal):
        s = r["system"]
        sub = [x["T"] for x in rows if x["system"] == s and np.isfinite(x["T"])]
        x_lab = max([r["T"]] + sub) if r["reachable"] else 0.0
        if r["reachable"]:
            ax.barh(i, r["T"], color="#257de0", height=0.6)
            ax.text(x_lab * 1.08, i, f"{r['T']:.3f} s", va="center", fontsize=8)
        else:
            ax.barh(i, SC["T_max"], color="0.9", hatch="//", edgecolor="0.6", height=0.6)
            ax.text(SC["T_max"] * 1.08 if SC["T_max"] > 0 else 0, i,
                    f"nieosiagalne ({r['dpsi_at_max']:.2f} deg w {SC['T_max']:g} s)",
                    va="center", fontsize=8)
        if s in ("movable_nose", "aerobrakes") and len(sub) > 1:
            ax.plot([min(sub), max(sub)], [i, i], color="k", lw=2)
    ax.set_yticks(range(len(nominal)))
    ax.set_yticklabels([LABELS[r["system"]] for r in nominal])
    ax.set_xscale("log")
    ax.set_xlabel("czas trzymania komendy [s] (skala log); jets: czas pracy impulsow")
    ax.set_title(f"TEST 2: czas komendy potrzebny do Dpsi = {SC['target']:g} deg "
                 f"(czarna kreska = pasmo niepewnosci)", fontsize=10)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(out / "test2_required_time.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", nargs="+", default=["1", "2"])
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    ap.add_argument("--t-cmd", type=float, default=SC["T_cmd"])
    ap.add_argument("--target", type=float, default=SC["target"])
    ap.add_argument("--t-max", type=float, default=SC["T_max"])
    ap.add_argument("--V0", type=float, default=SC["V0"])
    ap.add_argument("--h0", type=float, default=SC["h0"])
    ap.add_argument("--elev", type=float, default=SC["elev"])
    ap.add_argument("--actuators", choices=["ideal", "config"], default="ideal")
    ap.add_argument("--no-bands", action="store_true", help="bez naroznikow niepewnosci")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "control_comparison"))
    a = ap.parse_args()
    SC.update(T_cmd=a.t_cmd, target=a.target, T_max=a.t_max, V0=a.V0, h0=a.h0, elev=a.elev,
              actuators=a.actuators)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(s, v) for s in a.systems for v in (variants(s)[:1] if a.no_bands else variants(s))]
    print(f"Scenariusz: {SC}")
    t0 = time.time()
    if "1" in a.test:
        rows = run_pool(test1_task, tasks, a.jobs)
        report_test1(rows, out)
        plot_test1(rows, out)
    if "2" in a.test:
        if not a.no_bands:
            # test 2 tylko dla wariantu nominalnego i naroznikow skrajnych z testu 1
            if "1" not in a.test:
                rows = run_pool(test1_task, [t for t in tasks if t[0] in ("aerobrakes",)], a.jobs)
            ext = {}
            for s in ("aerobrakes",):
                rs = [r for r in rows if r["system"] == s and r["variant"] != "None"]
                if rs:
                    lo = min(rs, key=lambda r: r["dpsi"])
                    hi = max(rs, key=lambda r: r["dpsi"])
                    vs = variants(s)
                    ext[s] = [next(v for v in vs if str(v) == lo["variant"]),
                              next(v for v in vs if str(v) == hi["variant"])]
            tasks = [(s, v) for s in a.systems for v in variants(s, ext)]
        rows2 = run_pool(test2_task, tasks, a.jobs)
        report_test2(rows2, out)
        plot_test2(rows2, out)
    print(f"\nWyniki: {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
