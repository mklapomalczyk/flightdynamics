"""
control/system.py
=================
Spina lancuch: command -> actuator -> effector(y) -> ControlWrench.

To JEDYNY obiekt, o ktorym wie ForceModel6DOF.

Bezstanowosc jest wymogiem, nie stylem: derivatives() modelu sil jest wolane
w punktach posrednich RK45 (niemonotonicznie w czasie, kilka razy na krok),
wiec compute() musi byc czysta funkcja (fs, xa). Zaden obiekt w control/ nie
modyfikuje swoich atrybutow poza __init__.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .actuator import Actuator, PassthroughActuator, SecondOrderActuator
from .commander import Commander, ZeroCommander
from .effectors.base import Effector
from .types import ControlWrench, FlightState


class ControlSystem:
    """Lancuch sterowania."""

    def __init__(self, commander: Optional[Commander] = None,
                 actuator: Optional[Actuator] = None,
                 effectors: Optional[Sequence[Effector]] = None,
                 enabled: bool = True):
        self.commander = commander if commander is not None else ZeroCommander()
        self.actuator  = actuator  if actuator  is not None else PassthroughActuator()
        self.effectors: List[Effector] = list(effectors or [])
        self.enabled = bool(enabled)

    # Uklad stanow sterowania w wektorze solvera:
    #   [stany sterownika (n_commander_states) | stany aktuatora]
    @property
    def n_commander_states(self) -> int:
        return int(getattr(self.commander, "n_states", 0))

    @property
    def n_states(self) -> int:
        """Dodatkowe stany ODE: sterownika (np. calka PID) + aktuatora."""
        return self.n_commander_states + int(self.actuator.n_states)

    def initial_state(self) -> np.ndarray:
        xc = (self.commander.initial_state() if self.n_commander_states
              else np.zeros(0))
        return np.concatenate([xc, self.actuator.initial_state()])

    def _split(self, x: Optional[np.ndarray]):
        nc = self.n_commander_states
        if x is None:
            return None, None
        x = np.asarray(x, float)
        return x[:nc], x[nc:]

    def _command(self, fs: FlightState, xc):
        if self.n_commander_states:
            return self.commander.command_state(fs, xc)
        return self.commander.command(fs)

    def compute(self, fs: FlightState,
                x: Optional[np.ndarray] = None) -> ControlWrench:
        if not self.enabled or not self.effectors:
            return ControlWrench()
        xc, xa = self._split(x)
        cmd = self._command(fs, xc)
        u   = self.actuator.output(cmd, fs, xa)
        out = ControlWrench()
        for eff in self.effectors:
            out = out + eff.wrench(u, fs)
        g = lambda i: float(cmd.u[i]) if len(cmd.u) > i else 0.0
        out.diag["d_pitch_cmd"] = g(0)
        out.diag["d_yaw_cmd"] = g(1)
        out.diag["d_roll_cmd"] = g(2)
        return out

    def actuator_derivatives(self, fs: FlightState,
                             x: Optional[np.ndarray] = None) -> np.ndarray:
        """Pochodne WSZYSTKICH stanow sterowania: [sterownik | aktuator]
        (nazwa historyczna; pusty wektor gdy brak stanow)."""
        if self.n_states == 0:
            return np.zeros(0)
        if not self.enabled:
            return np.zeros(self.n_states)
        xc, xa = self._split(x)
        cmd = self._command(fs, xc)
        dc = (np.asarray(self.commander.state_derivatives(fs, xc), float)
              if self.n_commander_states else np.zeros(0))
        da = (np.asarray(self.actuator.derivatives(cmd, fs, xa), float)
              if self.actuator.n_states else np.zeros(0))
        return np.concatenate([dc, da])


def build_actuator_from_config(act_cfg, n_channels: int = 3) -> Actuator:
    """Tworzy aktuator z ActuatorConfig (datcom_io/config_reader.py)."""
    if act_cfg is None or act_cfg.type == "zero_order":
        return PassthroughActuator()
    if act_cfg.type == "second_order":
        return SecondOrderActuator(
            n_channels       = n_channels,
            wn               = act_cfg.wn,
            zeta             = act_cfg.zeta,
            rate_limit_deg_s = act_cfg.rate_limit_deg_s,
            pos_limit_deg    = act_cfg.pos_limit_deg,
        )
    raise ValueError(f"Nieznany typ aktuatora: {act_cfg.type!r} "
                     f"(dozwolone: 'zero_order', 'second_order')")
