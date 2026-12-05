"""
control/canard_pair.py
======================
Dual-spin z PARA canardow na glowicy obracanej silnikiem w lozysku
(control_type: canard_pair) — aerodynamika pary z sweepa DATCOM.

DANE (run_control_datcom.py pair)
---------------------------------
  datcom_nopair.out        — kadlub + ogon (pasywna aero modelu, odniesienie),
  datcom_pair_psiXX.out    — para obrocona o psi wzgledem pletw ogona
                             (PHIF = 90+psi, 270+psi), sweep wychylenia d_lift.
Przyrost od pary:  dC = C(z para) - C(bez pary)  dla CN, CY, CM, CLN, CLL, CA.
Zawiera bezposrednie obciazenie pary ORAZ obciazenie indukowane jej wirami na
ogonie (dla 70 mm: ogon kasuje 35-68% sily pary w zaleznosci od psi).

MODEL
-----
  dC = dC_pas(alpha_t, Mach, psi_c)  obrocone o phi_a   (delta = 0, od alfy)
     + dC_ster(Mach, phi_rel, delta)                     (alpha = 0, od delta)

  * Czesc STERUJACA: zalezy od kata pary wzgledem pletw ogona phi_rel
    (interferencja). Okres 90 deg (4 pletwy): phi_rel = k*90 + psi, psi w
    [0, 90) -> dC(psi) obrocone o k*90 (para + ogon obrocone razem wygladaja
    tak samo). Punkt psi = 90 to obrocone psi = 0.
  * Czesc PASYWNA (delta = 0): odpowiedz pary na kat natarcia — liczona w
    ukladzie przeplywu poprzecznego (alpha_t = calkowity kat natarcia,
    phi_a = aerodynamiczny kat przechylenia), z katem pary wzgledem przeplywu
    psi_c = phi_rel - phi_a, i obrocona o phi_a do ukladu ciala. Przy beta = 0
    to dokladnie dane DATCOM; przy slizgu pomija orientacje ogona wzgledem
    przeplywu (ogon krzyzowy ~ symetryczny).
    UWAGA: symetria 90 deg czesci sterujacej NIE dotyczy czesci pasywnej —
    obrot pary i ogona o 90 deg przy przeplywie w plaszczyznie pitch to inna
    konfiguracja (para pionowa jest wtedy ustawiona krawedzia do przeplywu).
    Czesc pasywna ma okres 180 deg (para 2 paneli) i symetrie lustrzana
    wzgledem plaszczyzny pitch (psi -> -psi: CY, CLN, CLL zmieniaja znak),
    stad passive(180 - psi) = lustro(passive(psi)); przy psi = 90 (para
    krawedzia do przeplywu) skladowe boczne = 0.
  * Roll (CLL): para wychylona w jedna strone nie daje wlasnego rolla
    (symetria), wiec przyrost CLL z DATCOM to efekt na OGONIE -> sekcja tylna
    (ControlWrench.M[0]). Glowica dostaje roll tylko od silnika w lozysku.
  * Momenty wzgledem xcg_ref decku (jak AeroSurfaceEffector).

KONWENCJE (uklad ciala: X-przod, Y-prawo, Z-dol; DATCOM)
---------------------------------------------------------
  CN > 0 -> sila w -Z (do gory), CY > 0 -> +Y, CM > 0 nos w gore (+My),
  CLN > 0 nos w prawo (+Mz), CA > 0 -> -X. Obrot o kat t wokol +X (jak
  phi_rel, PHIF): wektory sily (CY, -CN) i momentu (CM, CLN) obracane macierza
  R(t); CLL i CA bez zmian.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .effectors.base import Effector
from .types import ControlWrench, FlightState

KEYS = ("CN", "CY", "CM", "CLN", "CLL", "CA")
PERIOD_DEG = 90.0


def rotate_coeffs(c: Dict[str, float], theta: float) -> Dict[str, float]:
    """Obrot wspolczynnikow o kat theta [rad] wokol osi X (jak phi_rel)."""
    ct, st = np.cos(theta), np.sin(theta)
    out = dict(c)
    out["CY"] = ct * c["CY"] + st * c["CN"]
    out["CN"] = -st * c["CY"] + ct * c["CN"]
    out["CM"] = ct * c["CM"] - st * c["CLN"]
    out["CLN"] = st * c["CM"] + ct * c["CLN"]
    return out


def _rotate_arrays(d: Dict[str, np.ndarray], theta: float) -> Dict[str, np.ndarray]:
    return rotate_coeffs(d, theta)          # dziala tez na tablicach numpy


@dataclass
class PairAeroTable:
    """Przyrost wspolczynnikow od pary canardow (patrz docstring modulu)."""
    psi_deg:   np.ndarray                    # (n_psi,) 0..90 wlacznie
    alpha_deg: np.ndarray                    # (n_alpha,)
    mach:      np.ndarray                    # (n_mach,)
    delta_deg: np.ndarray                    # (n_delta,) rosnaco, z zerem
    passive:   Dict[str, np.ndarray]         # key -> (n_psi_pas, n_alpha, n_mach), delta = 0
    control:   Dict[str, np.ndarray]         # key -> (n_psi, n_mach, n_delta), alpha = 0
    psi_pas_deg: Optional[np.ndarray] = None  # siatka czesci pasywnej 0..180 (okres 180)
    xcg_ref:   float = 0.0
    S_ref:     float = 0.0
    d_ref:     float = 0.0
    _ip: Optional[dict] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        self._build()

    def _build(self):
        gp = (self.psi_pas_deg, self.alpha_deg, self.mach)
        gc = (self.psi_deg, self.mach, self.delta_deg)
        mk = lambda g, v: RegularGridInterpolator(g, v, method="linear",
                                                  bounds_error=False, fill_value=None)
        self._ip = {"pas": {k: mk(gp, self.passive[k]) for k in KEYS},
                    "ctl": {k: mk(gc, self.control[k]) for k in KEYS}}

    def __getstate__(self):
        s = self.__dict__.copy(); s["_ip"] = None; return s

    def __setstate__(self, st):
        self.__dict__.update(st); self._build()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _reduce(phi_deg: float) -> Tuple[int, float]:
        """phi = k*90 + psi, psi w [0, 90)."""
        k = int(np.floor(phi_deg / PERIOD_DEG))
        return k, phi_deg - k * PERIOD_DEG

    def _clip(self, v, grid):
        return float(np.clip(v, grid[0], grid[-1]))

    def control_coeffs(self, mach: float, phi_rel: float, delta_deg: float) -> Dict[str, float]:
        """Czesc sterujaca (alpha = 0) w ukladzie ciala."""
        k, psi = self._reduce(np.degrees(phi_rel))
        pt = np.array([[psi, self._clip(mach, self.mach), self._clip(delta_deg, self.delta_deg)]])
        c = {key: float(ip(pt)[0]) for key, ip in self._ip["ctl"].items()}
        return rotate_coeffs(c, np.radians(k * PERIOD_DEG)) if k % 4 else c

    def passive_coeffs(self, mach: float, alpha_t: float, phi_a: float,
                       phi_rel: float) -> Dict[str, float]:
        """Czesc pasywna (delta = 0): w ukladzie przeplywu, obrocona o phi_a."""
        # Okres 180 deg (para 2 paneli); brak obrotu o wielokrotnosc okresu —
        # para obrocona o 180 deg wyglada identycznie.
        psi = float(np.degrees(phi_rel - phi_a)) % 180.0
        pt = np.array([[psi, self._clip(np.degrees(alpha_t), self.alpha_deg),
                        self._clip(mach, self.mach)]])
        c = {key: float(ip(pt)[0]) for key, ip in self._ip["pas"].items()}
        return rotate_coeffs(c, phi_a)


# ---------------------------------------------------------------------------
def _grid(group, key, alpha, mach):
    out = np.zeros((len(alpha), len(mach)))
    for j, M in enumerate(mach):
        c = group.get_case(M)
        out[:, j] = np.interp(alpha, np.asarray(c.alpha, float),
                              np.asarray(getattr(c, key), float))
    return out


def build_pair_table(run_dir, psi_list=None, verbose: bool = True) -> PairAeroTable:
    """Buduje PairAeroTable z wynikow `run_control_datcom.py pair`."""
    from datcom_io.missile_datcom_reader import parse_missile_datcom_cases
    run_dir = Path(run_dir)
    nop = parse_missile_datcom_cases(run_dir / "datcom_nopair.out")[0]
    alpha = np.asarray(nop.cases[0].alpha, float)
    mach = np.asarray(sorted(c.mach for c in nop.cases), float)
    lref = float(nop.cases[0].lref)
    if psi_list is None:
        psi_list = sorted(int(m.group(1)) for p in run_dir.glob("datcom_pair_psi*.out")
                          if (m := re.search(r"psi(\d+)", p.stem)))
    if not psi_list or psi_list[0] != 0:
        raise ValueError(f"{run_dir}: brak sweepa pary zaczynajacego sie od psi=0")
    base_nop = {k: _grid(nop, k, alpha, mach) for k in KEYS}

    pas, ctl, deltas = {k: [] for k in KEYS}, {k: [] for k in KEYS}, None
    for psi in psi_list:
        gs = parse_missile_datcom_cases(run_dir / f"datcom_pair_psi{psi:02d}.out")
        n_m = len(gs[0].cases)
        per_d = {}
        for g in gs[1:]:
            m = re.search(r"DELTA\s*=\s*([-+]?\d+(?:\.\d+)?)", g.cases[0].case_label or "")
            if m and len(g.cases) == n_m:
                per_d[float(m.group(1))] = g
        d_sorted = np.array(sorted(per_d))
        if deltas is None:
            deltas = d_sorted
        elif not np.allclose(deltas, d_sorted):
            raise ValueError(f"psi={psi}: inny sweep wychylen niz dla psi={psi_list[0]}")
        i_a0 = int(np.argmin(np.abs(alpha)))
        for k in KEYS:
            base = _grid(gs[0], k, alpha, mach) - base_nop[k]
            pas[k].append(base)
            ctl[k].append(np.stack([(_grid(per_d[d], k, alpha, mach) - base_nop[k])[i_a0]
                                    - base[i_a0] for d in deltas], axis=-1))   # (n_mach, n_delta)
        if verbose:
            print(f"[pair] psi={psi:2d} deg: {len(per_d)} wychylen, Mach {mach.min()}-{mach.max()}")

    psi_arr = np.array(psi_list, float)
    pas = {k: np.stack(v) for k, v in pas.items()}
    ctl = {k: np.stack(v) for k, v in ctl.items()}
    # Czesc STERUJACA (alpha = 0): okres 90 deg, psi = 90 to psi = 0 obrocone.
    if psi_arr[-1] < PERIOD_DEG:
        r_ctl = _rotate_arrays({k: ctl[k][0] for k in KEYS}, np.radians(PERIOD_DEG))
        ctl = {k: np.concatenate([ctl[k], r_ctl[k][None]]) for k in KEYS}
    psi_ctl = np.append(psi_arr, PERIOD_DEG) if psi_arr[-1] < PERIOD_DEG else psi_arr
    # Czesc PASYWNA: okres 180 deg + lustro wzgledem plaszczyzny pitch:
    # passive(180 - psi) = lustro(passive(psi)), lustro: CY, CLN, CLL -> minus.
    odd = ("CY", "CLN", "CLL")
    mir_idx = [i for i, ps in enumerate(psi_arr) if 0.0 <= ps < 90.0][::-1]
    psi_pas = np.concatenate([psi_arr, 180.0 - psi_arr[mir_idx]])
    pas = {k: np.concatenate([pas[k], (-1.0 if k in odd else 1.0) * pas[k][mir_idx]])
           for k in KEYS}
    return PairAeroTable(psi_deg=psi_ctl, alpha_deg=alpha, mach=mach, delta_deg=deltas,
                         passive=pas, control=ctl, psi_pas_deg=psi_pas,
                         xcg_ref=float(nop.cases[0].xcg),
                         S_ref=float(nop.cases[0].sref), d_ref=lref)


# ---------------------------------------------------------------------------
class CanardPairEffector(Effector):
    """
    Para canardow na glowicy dual-spin — sily i momenty z PairAeroTable.

    Wychylenie pary:
      mode "baseline": stale fixed_deflection_deg (komenda ignorowana),
      mode "advanced": u[channel_index] [deg], przyciete do max_deflection_deg.
    Roll z tablicy -> sekcja tylna (M[0]); glowica nie dostaje rolla od pary.
    """

    channels = ("d_lift",)

    def __init__(self, table: PairAeroTable, S_ref: float, d_ref: float,
                 mode: str = "baseline", fixed_deflection_deg: float = 5.0,
                 max_deflection_deg: float = 10.0, channel_index: int = 0,
                 name: str = "canard_pair"):
        if mode not in ("baseline", "advanced"):
            raise ValueError(f"CanardPairEffector: mode {mode!r} (baseline|advanced)")
        if abs(d_ref - table.d_ref) > 0.05 * d_ref and table.d_ref > 0:
            raise ValueError(f"CanardPairEffector: tablica w LREF={table.d_ref} m, "
                             f"model mnozy przez d_ref={d_ref} m — przelicz DATCOM")
        self.table, self.S_ref, self.d_ref = table, float(S_ref), float(d_ref)
        self.mode, self.name = mode, name
        self.fixed = float(fixed_deflection_deg)
        self.max_defl = float(max_deflection_deg)
        self.idx = int(channel_index)

    @classmethod
    def from_geometry(cls, table, geom, **kw):
        return cls(table, geom.S_ref, geom.d_ref, **kw)

    def deflection(self, u: np.ndarray) -> float:
        if self.mode == "baseline":
            return self.fixed
        u = np.asarray(u, float)
        d = float(u[self.idx]) if u.size > self.idx else 0.0
        return float(np.clip(d, -self.max_defl, self.max_defl))

    @staticmethod
    def crossflow(fs: FlightState) -> Tuple[float, float]:
        """(alpha_t, phi_a): calkowity kat natarcia i aerodynamiczny kat
        przechylenia, R(phi_a) (0,0,Vt) = (0, v, w)."""
        V = fs.speed if fs.speed > 1e-6 else 1.0
        v = V * np.sin(fs.beta)
        u = V * np.cos(fs.beta) * np.cos(fs.alpha)
        w = V * np.cos(fs.beta) * np.sin(fs.alpha)
        vt = np.hypot(v, w)
        alpha_t = float(np.arctan2(vt, u))
        phi_a = float(np.arctan2(-v, w)) if vt > 1e-9 else 0.0
        return alpha_t, phi_a

    def coeffs(self, fs: FlightState, delta_deg: float) -> Dict[str, float]:
        alpha_t, phi_a = self.crossflow(fs)
        cp = self.table.passive_coeffs(fs.mach, alpha_t, phi_a, fs.phi_rel)
        cc = self.table.control_coeffs(fs.mach, fs.phi_rel, delta_deg)
        return {k: cp[k] + cc[k] for k in KEYS}

    def wrench(self, u: np.ndarray, fs: FlightState) -> ControlWrench:
        d = self.deflection(u)
        if fs.q_dyn <= 0.0:
            return ControlWrench(diag={"d_lift_act": d})
        c = self.coeffs(fs, d)
        qS = fs.q_dyn * self.S_ref
        qSd = qS * self.d_ref
        F = np.array([-c["CA"] * qS, c["CY"] * qS, -c["CN"] * qS])
        M = np.array([c["CLL"] * qSd, c["CM"] * qSd, c["CLN"] * qSd])
        diag = {"d_lift_act": d, "phi_rel_deg": float(np.degrees(fs.phi_rel)),
                "M_ctrl": float(M[1]), "M_ctrl_yaw": float(M[2]),
                "M_ctrl_roll": float(M[0])}
        return ControlWrench(F=F, M=M, diag=diag, Mx_fwd=0.0)


# ---------------------------------------------------------------------------
# Silnik w lozysku i sterownik kierunku sily
# ---------------------------------------------------------------------------
from .commander import Commander                       # noqa: E402
from .types import ControlCommand                      # noqa: E402

PAIR_CHANNELS = ("d_lift", "motor_torque")


class BearingMotorEffector(Effector):
    """
    Silnik w lozysku dual-spin: moment WEWNETRZNY miedzy sekcjami.
      +T na sekcje przednia (ControlWrench.Mx_fwd), -T (reakcja) na tylna (M[0]).
    Komenda u[channel_index] = moment [N*m], przyciety do +-max_torque.
    Bez dual-spin oba skladniki sumuja sie do zera (jedna bryla) — poprawnie.
    """

    channels = ("motor_torque",)

    def __init__(self, max_torque: float, channel_index: int = 1, name: str = "bearing_motor"):
        if max_torque <= 0.0:
            raise ValueError("BearingMotorEffector: max_torque musi byc > 0")
        self.max_torque, self.idx, self.name = float(max_torque), int(channel_index), name

    def torque(self, u: np.ndarray) -> float:
        u = np.asarray(u, float)
        t = float(u[self.idx]) if u.size > self.idx else 0.0
        return float(np.clip(t, -self.max_torque, self.max_torque))

    def wrench(self, u: np.ndarray, fs: FlightState) -> ControlWrench:
        T = self.torque(u)
        return ControlWrench(M=np.array([-T, 0.0, 0.0]), Mx_fwd=T,
                             diag={"motor_torque": T})


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def vertical_reference(fs: FlightState) -> Tuple[float, float]:
    """
    (theta_up, s): kat kierunku "do gory" (przeciwnie do grawitacji) w
    plaszczyznie poprzecznej ciala, w tej samej mierze co phi_rel —
    d(theta) = R(theta) (0, 0, -1) = (0, sin theta, -cos theta) — oraz
    s = |rzut pionu na te plaszczyzne| = cos(elewacji osi). Przy osi bliskiej
    pionu (s -> 0) kierunek "do gory" jest nieokreslony.
    """
    from core.quaternion import quat_to_dcm
    R = quat_to_dcm(np.asarray(fs.quat, float))
    up = -R[:, 2]                                  # launch Z w dol -> gora = -Z
    s = float(np.hypot(up[1], up[2]))
    if s < 1e-12:
        return 0.0, 0.0
    return float(np.arctan2(up[1], -up[2])), s


def up_angle_body(fs: FlightState) -> float:
    """Kat kierunku "do gory" w plaszczyznie poprzecznej ciala (patrz
    vertical_reference); 0 przy osi dokladnie pionowej."""
    return vertical_reference(fs)[0]


class ForceDirectionCommander(Commander):
    """
    Kierunek sily nosnej pary canardow WZGLEDEM PIONU (gamma: 0 = do gory,
    +90 = w prawo patrzac od tylu, zgodnie z dodatnim obrotem wokol osi X).

    Zadany kat glowicy wzgledem tylu: phi_cmd = theta_up + gamma (theta_up =
    kierunek pionu w ukladzie ciala). Uchyb e = phi_cmd - phi_rel zmienia sie
    jak de/dt ~ -p_fwd (pion obraca sie w ukladzie ciala razem z wirujacym
    tylem, co znosi sie w phi_rel), wiec regulator PID:
        T = Kp*e + Ki*I - Kd*p_fwd - c_lozyska*(p - p_fwd),   dI/dt = e
    (ostatni czlon kompensuje tarcie lozyska ciagnace glowice za tylem).
    Calka I (stan wlasny sterownika w wektorze solvera) usuwa uchyb ustalony
    od stalych momentow na glowicy — niesymetria montazu, tarcie — ktore bez
    niej dawaly uchyb ~ M / Kp (dziesiatki stopni przy duzym q).

    Wzmocnienia z pasma (obiekt Ixx_fwd * s^2, bieguny zamknietej petli
    (s + w)(s^2 + 2 zeta w s + w^2), w = 2 pi bandwidth_hz):
        Kd = J (2 zeta + 1) w,   Kp = J (2 zeta + 1) w^2,   Ki = J w^3.
    integral=False: dawny PD, Kp = J w^2, Kd = 2 zeta J w.

    Anti-windup: calka stoi, gdy moment przed przycieciem przekracza limit
    silnika (torque_limit) w tym samym kierunku co uchyb. Brak komendy:
    calka wygasa (stala reset_tau_s). Os blisko pionu: calka stoi, a jej
    wklad dalej kompensuje zaklocenie.

    Os blisko pionu (elewacja > 90 - min_vertical_deg): kierunek "do gory"
    w plaszczyznie poprzecznej jest nieokreslony — sterownik tylko tlumi
    obrot glowicy (T = -Kd*p_fwd + kompensacja tarcia), czyli trzyma jej
    ostatnie ustawienie, zamiast gonic przeskakujacy kierunek. Uwaga: sila
    "do gory" przy stromym torze sama obraca os w strone pionu.

    BRAK KOMENDY: gamma_deg = None (albo funkcja zwracajaca None w danej
    chwili) -> silnik nie daje momentu (T = 0), glowica obraca sie swobodnie
    pod dzialaniem wlasnych momentow (tlumienie, niesymetria montazu, tarcie
    lozyska, patrz forces/force_model6.py).

    Kanaly: ("d_lift", "motor_torque"). d_lift = delta_deg (tryb advanced)
    albo 0 (baseline — efektor pary i tak uzywa stalego wychylenia).
    gamma_deg / delta_deg: liczba albo funkcja czasu t -> wartosc.
    Uwaga: steruje ORIENTACJA pary; kierunek wypadkowej sily odchyla sie od
    niej o kilkanascie stopni przez interferencje z ogonem (patrz tablica),
    co przy szybko wirujacym tyle usrednia sie do zera.
    """

    channels = PAIR_CHANNELS

    def __init__(self, gamma_deg, ixx_fwd: float, bandwidth_hz: float = 5.0,
                 zeta: float = 0.7, delta_deg=None, bearing_friction: float = 0.0,
                 min_vertical_deg: float = 2.0, integral: bool = True,
                 torque_limit: Optional[float] = None, reset_tau_s: float = 0.05):
        wn = 2.0 * np.pi * float(bandwidth_hz)
        J = float(ixx_fwd)
        self.s_min = float(np.sin(np.radians(min_vertical_deg)))
        self.integral = bool(integral)
        if self.integral:
            self.kd = J * (2.0 * zeta + 1.0) * wn
            self.kp = J * (2.0 * zeta + 1.0) * wn ** 2
            self.ki = J * wn ** 3
        else:
            self.kp = J * wn ** 2
            self.kd = 2.0 * float(zeta) * J * wn
            self.ki = 0.0
        self.n_states = 1 if self.integral else 0
        self.torque_limit = None if torque_limit is None else float(torque_limit)
        self.reset_tau = float(reset_tau_s)
        self.gamma = gamma_deg
        self.delta = delta_deg
        self.c_bearing = float(bearing_friction)

    @staticmethod
    def _val(x, t):
        v = x(t) if callable(x) else x
        return None if v is None else float(v)

    def errors(self, fs: FlightState) -> Tuple[float, float, bool]:
        """(uchyb kata [rad], zadany kat glowicy wzgledem tylu [rad],
        czy odniesienie pionowe jest okreslone)."""
        theta_up, s = vertical_reference(fs)
        g = self._val(self.gamma, fs.t)
        if g is None:
            return 0.0, float("nan"), False
        phi_cmd = theta_up + np.radians(g)
        return _wrap(phi_cmd - fs.phi_rel), phi_cmd, s >= self.s_min

    def _torque(self, fs: FlightState, I: float):
        """(moment przed przycieciem [N*m], uchyb [rad], odniesienie OK);
        None gdy brak komendy kierunku."""
        if self._val(self.gamma, fs.t) is None:
            return None
        e, _, valid = self.errors(fs)
        T = ((self.kp * e if valid else 0.0) + self.ki * I - self.kd * fs.p_fwd
             - self.c_bearing * (fs.p - fs.p_fwd))
        return T, e, valid

    @staticmethod
    def _I(xc) -> float:
        return float(xc[0]) if xc is not None and len(xc) > 0 else 0.0

    def command_state(self, fs: FlightState, xc) -> ControlCommand:
        d = 0.0 if self.delta is None else (self._val(self.delta, fs.t) or 0.0)
        r = self._torque(fs, self._I(xc) if self.integral else 0.0)
        T = 0.0 if r is None else r[0]      # brak komendy -> glowica swobodna
        return ControlCommand(t=fs.t, u=np.array([d, T]), channels=self.channels)

    def command(self, fs: FlightState) -> ControlCommand:
        """Bez stanow (np. wywolanie poza solverem): calka = 0."""
        return self.command_state(fs, None)

    def state_derivatives(self, fs: FlightState, xc) -> np.ndarray:
        if not self.integral:
            return np.zeros(0)
        I = self._I(xc)
        r = self._torque(fs, I)
        if r is None:                        # brak komendy: calka wygasa
            return np.array([-I / self.reset_tau])
        T, e, valid = r
        if not valid:                        # pion nieokreslony: calka stoi
            return np.array([0.0])
        if (self.torque_limit is not None and abs(T) >= self.torque_limit
                and np.sign(T) == np.sign(e)):
            return np.array([0.0])           # anti-windup: silnik nasycony
        return np.array([e])


def build_canard_pair_control(cfg, geom, table: Optional[PairAeroTable] = None,
                              gamma_deg=0.0, delta_deg=None,
                              bandwidth_hz: float = 5.0, zeta: float = 0.7,
                              run_dir=None, integral: bool = True):
    """
    ControlSystem dla control_type: canard_pair z konfiguracji:
      CanardPairEffector (tryb, stale/max wychylenie z sekcji canard_pair),
      BearingMotorEffector (limit momentu), ForceDirectionCommander
      (Ixx glowicy i tarcie lozyska z sekcji dual_spin).
    """
    from .actuator import PassthroughActuator
    from .system import ControlSystem
    if getattr(cfg, "control_type", None) != "canard_pair" or cfg.canard_pair is None:
        raise ValueError("build_canard_pair_control: wymaga control_type: canard_pair")
    cp, ds = cfg.canard_pair, cfg.dual_spin
    if table is None:
        if run_dir is None:
            run_dir = Path(__file__).resolve().parent.parent / "datcom_runs" / cfg.name
        table = build_pair_table(run_dir, verbose=False)
    pair = CanardPairEffector.from_geometry(
        table, geom, mode=cp.mode, fixed_deflection_deg=cp.deflection_deg,
        max_deflection_deg=cp.max_deflection_deg, channel_index=0)
    motor = BearingMotorEffector(cp.motor_max_torque, channel_index=1)
    cmd = ForceDirectionCommander(
        gamma_deg, ixx_fwd=ds.forward.Ixx, bandwidth_hz=bandwidth_hz, zeta=zeta,
        delta_deg=delta_deg if cp.mode == "advanced" else None,
        bearing_friction=ds.bearing_friction, integral=integral,
        torque_limit=cp.motor_max_torque)
    return ControlSystem(cmd, PassthroughActuator(), [pair, motor])
