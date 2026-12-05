"""
run_control_datcom.py
=====================
Generuje decki DATCOM potrzebne dla modulu sterowania i (jesli DATCOM jest
dostepny) uruchamia je, a nastepnie buduje tablice pochodnych sterowania.

Trzy zadania:

  1. ctrl   — sweep wychylen canardow (jeden deck skladany SAVE/NEXT CASE:
              3 wzorce x 11 wychylen -10..+10 co 2 deg)
  2. gam    — para decków bazowych: BEZ GAM (nowe, poprawne) i Z GAM (stare,
              z podwojonym zaklinowaniem) — do testu A/B, patrz
              tests/test_gam_baseline_compare.py
  3. all    — oba powyzsze

Na Linuksie (brak MissileDATCOM.exe) skrypt tylko GENERUJE decki i wypisuje,
co uruchomic na Windows. Na Windows uruchamia DATCOM i od razu buduje tablice.

Uzycie:
    python run_control_datcom.py            # = all, tylko generacja jesli brak exe
    python run_control_datcom.py ctrl
    python run_control_datcom.py gam
    python run_control_datcom.py all --run  # wymus uruchomienie DATCOM
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from control.derivatives import PANEL_PATTERNS, PAIR_PATTERNS
from datcom_io.config_reader import load_config
from datcom_io.missile_datcom_generator import (_effective_fin_sets,
                                                generate_missile_datcom_input)

CANARD_CASE  = "rocket_70mm_canards"
BASELINE_CASE = "rocket_70mm_baseline"
BASELINE_CANT = 0.6      # ten sam cant co zwalidowany przypadek lotu 19


def _runs_dir(case: str) -> Path:
    d = ROOT / "datcom_runs" / case
    d.mkdir(parents=True, exist_ok=True)
    return d


def _datcom_available() -> bool:
    return (ROOT / "datcom" / "MissileDATCOM.exe").exists() and sys.platform.startswith("win")


def build_delta_cases(cfg, sweep_deg):
    """Lista przypadkow $DEFLCT: kazdy wzorzec x kazde wychylenie."""
    _eff, ctrl_idx = _effective_fin_sets(cfg)
    if not ctrl_idx:
        raise SystemExit(f"{cfg.name}: brak control_surfaces w konfiguracji")
    ci = ctrl_idx[0]
    cases = []
    for chan, pattern in PANEL_PATTERNS.items():
        for d in sweep_deg:
            cases.append({
                "label": f"{chan.upper()} DELTA={d:+.1f}",
                "delta": {ci: [s * d for s in pattern]},
            })
    return cases, ci


def task_ctrl(do_run: bool, case: str = CANARD_CASE):
    """
    Sweep wychylen — JEDEN DECK NA KANAL, nie jeden na wszystko.

    Zmierzone empirycznie: DATCOM wywala sie (0xC00000A1) po ~20 przypadkach
    w jednym przebiegu skladanym — pierwszy pelny przebieg konczyl sie w
    polowie przypadku 21 z 34. Podzial na kanaly daje 12 przypadkow na deck
    (baza + 11 wychylen), czyli z duzym zapasem ponizej progu, a i tak jest to
    3 uruchomienia zamiast 33.

    `case` — nazwa konfiguracji (bez .yaml). Sweep deflektuje ZESTAW STEROWY
    wskazany przez _effective_fin_sets, wiec dziala tak samo dla canardow,
    ogona i skrzydel — rozni je tylko polozenie zestawu.
    """
    cfg = load_config(str(ROOT / "configurations" / f"{case}.yaml"))
    if cfg.control_type == "canard_pair":
        # Para na glowicy dual-spin nie nalezy do sweepa ukladu krzyzowego —
        # wlasciwy jest sweep obrotu pary (task_pair).
        print(f"[ctrl] {case}: control_type canard_pair -> sweep pary (zadanie 'pair')")
        return task_pair(do_run, case)
    if cfg.control_type == "movable_nose":
        print(f"[ctrl] {case}: control_type movable_nose -> sam nos (zadanie 'nose')")
        return task_nose(do_run, case)
    sweep = getattr(cfg, "control_sweep_deg", None) or \
        [-10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    all_cases, ci = build_delta_cases(cfg, sweep)

    run_dir = _runs_dir(case)
    eff, _ = _effective_fin_sets(cfg)
    print(f"\n[ctrl] zestawy pletw (od nosa): "
          f"{[(f.name, round(f.position,3)) for f, _ in eff]}")
    print(f"[ctrl] zestaw sterowy = $FINSET{ci}")
    print(f"[ctrl] sweep: {sweep}")

    decks, outs = [], []
    for chan in PANEL_PATTERNS:
        cases = [c for c in all_cases if c["label"].lower().startswith(chan)]
        if not cases:
            continue
        deck = run_dir / f"for005_ctrl_{chan}.dat"
        generate_missile_datcom_input(cfg, deck, delta_cases=cases)
        decks.append(deck)
        outs.append(run_dir / f"datcom_ctrl_{chan}.out")
        print(f"[ctrl] {chan:8s}: {len(cases)} przypadkow (+1 bazowy) -> {deck.name}")

    if do_run:
        from datcom_io.missile_datcom_runner import run_missile_datcom
        for deck, out in zip(decks, outs):
            run_missile_datcom(deck, run_dir, output_filename=out.name)
            print(f"[ctrl] wynik: {out}")
    return decks


def task_pair(do_run: bool, case: str):
    """
    Dual-spin z PARA canardow na glowicy (control_type: canard_pair).

    Decki:
      for005_nopair.dat         — kadlub + ogon (bez pary): pasywna aero
                                  i odniesienie dla przyrostu od pary,
      for005_pair_psiXX.dat     — para obrocona o psi wzgledem pletw ogona
                                  (PHIF = 90+psi, 270+psi), sweep wspolnego
                                  wychylenia d_lift (wzorzec PAIR_PATTERNS).
    Interferencja pary z 4 pletwami ogona ma okres 90 deg, stad psi 0..75.
    Jeden deck na kat = 12 przypadkow (baza + 11 wychylen), ponizej progu
    ~20 przypadkow, przy ktorym DATCOM sie wywraca (patrz task_ctrl).
    """
    cfg = load_config(str(ROOT / "configurations" / f"{case}.yaml"))
    if cfg.control_type != "canard_pair" or cfg.canard_pair is None:
        raise SystemExit(f"{case}: zadanie 'pair' wymaga control_type: canard_pair")
    sweep = getattr(cfg, "control_sweep_deg", None) or \
        [-10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    run_dir = _runs_dir(case)

    decks, outs = [], []
    deck_np = run_dir / "for005_nopair.dat"
    generate_missile_datcom_input(cfg, deck_np)          # bez zestawow mount: forward
    decks.append(deck_np); outs.append(run_dir / "datcom_nopair.out")
    print(f"[pair] bez pary (kadlub + ogon) -> {deck_np.name}")

    for psi in cfg.canard_pair.roll_sweep_deg:
        c = copy.deepcopy(cfg)
        pair = [cs for cs in c.control_surfaces if cs.mount == "forward"][0]
        pair.roll_offset = float(psi)
        eff, ctrl_idx = _effective_fin_sets(c, include_forward=True)
        ci = ctrl_idx[0]
        cases = [{"label": f"D_LIFT DELTA={d:+.1f}",
                  "delta": {ci: [k * d for k in PAIR_PATTERNS["d_lift"]]}}
                 for d in sweep]
        deck = run_dir / f"for005_pair_psi{int(round(psi)):02d}.dat"
        generate_missile_datcom_input(c, deck, delta_cases=cases, include_forward=True)
        decks.append(deck); outs.append(run_dir / f"datcom_pair_psi{int(round(psi)):02d}.out")
        print(f"[pair] psi={psi:5.1f} deg: para = $FINSET{ci}, {len(cases)} przypadkow "
              f"(+1 bazowy) -> {deck.name}")

    if do_run:
        from datcom_io.missile_datcom_runner import run_missile_datcom
        for deck, out in zip(decks, outs):
            run_missile_datcom(deck, run_dir, output_filename=out.name)
            print(f"[pair] wynik: {out}")
    return decks


def task_nose(do_run: bool, case: str):
    """
    Ruchomy nos (control_type: movable_nose): deck SAMEGO NOSA w sweepie kata
    natarcia (DATCOM 97 nie opisuje nosa wygietego — patrz
    control/movable_nose.py). Jeden przebieg: for005_nose.dat -> datcom_nose.out.
    """
    cfg = load_config(str(ROOT / "configurations" / f"{case}.yaml"))
    if cfg.control_type != "movable_nose" or cfg.movable_nose is None:
        raise SystemExit(f"{case}: zadanie 'nose' wymaga control_type: movable_nose")
    from datcom_io.missile_datcom_generator import generate_nose_alone_input
    run_dir = _runs_dir(case)
    deck = run_dir / "for005_nose.dat"
    generate_nose_alone_input(cfg, deck)
    print(f"[nose] sam nos (przegub x={cfg.movable_nose.hinge_x:.3f} m), alfa "
          f"{cfg.movable_nose.alpha_sweep_deg[0]:.0f}..{cfg.movable_nose.alpha_sweep_deg[-1]:.0f} deg "
          f"-> {deck.name}")
    if do_run:
        from datcom_io.missile_datcom_runner import run_missile_datcom
        run_missile_datcom(deck, run_dir, output_filename="datcom_nose.out")
        print(f"[nose] wynik: {run_dir / 'datcom_nose.out'}")
    return [deck]


def task_gam(do_run: bool):
    """Para decków do testu A/B usuniecia GAM."""
    cfg = load_config(str(ROOT / "configurations" / f"{BASELINE_CASE}.yaml"))
    for f in cfg.fins:
        f.cant_angle = BASELINE_CANT

    run_dir = _runs_dir(f"{BASELINE_CASE}_gamtest")
    d_no = run_dir / "for005_nogam.dat"
    d_gm = run_dir / "for005_gam.dat"
    generate_missile_datcom_input(cfg, d_no, emit_gam=False)
    generate_missile_datcom_input(cfg, d_gm, emit_gam=True)

    print(f"\n[gam] cant = {BASELINE_CANT} deg (jak zwalidowany lot 19)")
    print(f"[gam] BEZ GAM (nowe): {d_no}")
    print(f"[gam] Z GAM (stare):  {d_gm}")
    print("[gam] Roznica w decku to DOKLADNIE jedna linia (GAM=...).")

    if do_run:
        from datcom_io.missile_datcom_runner import run_missile_datcom
        run_missile_datcom(d_no, run_dir, output_filename="datcom_nogam.out")
        run_missile_datcom(d_gm, run_dir, output_filename="datcom_gam.out")
        print(f"[gam] wyniki w {run_dir}")
    return d_no, d_gm


def _arg_value(flag: str, default: str) -> str:
    """Wartosc opcji '--flag value' z sys.argv (prosty parser)."""
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def _normalize_case(case: str) -> str:
    """
    Nazwa konfiguracji z --case: przyjmuje 'rocket_x', 'rocket_x.yaml' albo
    sciezke 'configurations/rocket_x.yaml' (latwo o rozszerzenie przy
    kopiowaniu nazwy pliku — wczesniej dawalo to 'rocket_x.yaml.yaml').
    """
    name = Path(case).name
    for ext in (".yaml", ".yml"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
    if not (ROOT / "configurations" / f"{name}.yaml").exists():
        avail = sorted(p.stem for p in (ROOT / "configurations").glob("*.yaml"))
        raise SystemExit(f"Brak konfiguracji '{name}' w configurations/. Dostepne:\n  "
                         + "\n  ".join(avail))
    return name


def main():
    # task = pierwszy pozycyjny z {ctrl,gam,all,pair}; reszta (np. wartosc --case) pomijana
    pos = [a for a in sys.argv[1:] if a in ("ctrl", "gam", "all", "pair", "nose")]
    task = pos[0] if pos else "all"
    do_run = "--run" in sys.argv or _datcom_available()
    case_given = "--case" in sys.argv
    case = _normalize_case(_arg_value("--case", CANARD_CASE))

    if task not in ("ctrl", "gam", "all", "pair", "nose"):
        raise SystemExit(__doc__)

    print("=" * 70)
    print("DATCOM dla modulu sterowania")
    print("=" * 70)
    if task == "pair":
        task_pair(do_run, case)
    if task == "nose":
        task_nose(do_run, case)
    if task in ("ctrl", "all"):
        task_ctrl(do_run, case=case)
    # 'gam' nie zalezy od --case (zawsze baseline) — przy podanym --case
    # domyslne 'all' nie uruchamia go, zeby nie liczyc niepotrzebnie DATCOM.
    if task == "gam" or (task == "all" and not case_given):
        task_gam(do_run)

    if not do_run:
        print("\n" + "=" * 70)
        print("MissileDATCOM.exe niedostepny (Linux) — decki wygenerowane.")
        print(f"Na Windows uruchom:  python run_control_datcom.py {task if task != 'all' else 'ctrl'} --case {case} --run")
        print("Potem zacommituj pliki datcom_*.out — reszte da sie policzyc")
        print("i sprawdzic juz bez DATCOM.")
        print("=" * 70)


if __name__ == "__main__":
    main()
