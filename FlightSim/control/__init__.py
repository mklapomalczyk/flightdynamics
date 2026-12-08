"""
control — modul sterowania dla modelu 6DOF.

Lancuch:  command -> actuator -> effector(moment) -> model 6DOF

Dwa typy sterowania (YAML: control_type):
  canards        — ControlSystem + AeroSurfaceEffector (ciagle, przez ODE)
  reaction_jets  — ReactionJetSystem + ReactionJetEffector (dyskretne
                   odpalenia, calkowanie segmentami w core/solver6.py)

Przyklad:
    from control import ControlSystem, StepCommander, PassthroughActuator
    from control.effectors import AeroSurfaceEffector

    cs = ControlSystem(
        commander=StepCommander(t_step=3.0, amplitude_deg=2.0),
        actuator=PassthroughActuator(),
        effectors=[AeroSurfaceEffector(table)],
    )
    force_model = ForceModel6DOF(..., control=cs)
"""

from .types import ControlCommand, ControlWrench, FlightState
from .commander import Commander, ZeroCommander, StepCommander, ConstantCommander
from .actuator import Actuator, PassthroughActuator, SecondOrderActuator
from .effectors import (Effector, AeroSurfaceEffector, JetLayout, JetRow,
                        JetThrustProfile, ReactionJetEffector,
                        RotatingSectionEffector)
from .jets import (JetCommander, JetEvent, JetPulseRequest, JetTickContext,
                   LF_DIRECTIONS, NoJetCommander, ReactionJetSystem,
                   RollAwareJetCommander, ScheduleJetCommander,
                   build_reaction_jet_system)
from .derivatives import ControlDerivTable, PANEL_PATTERNS, fit_derivative_from_sweep
from .system import ControlSystem, build_actuator_from_config
from .increment_table import IncrementTable, IncrementTableEffector, PanelIncrementEffector
from .movable_nose import (NoseAeroTable, NoseAloneLoadModel, build_movable_nose_control,
                           build_nose_table, generate_nose_increment_table,
                           movable_nose_effector, placeholder_nose_table,
                           screening_nose_table, NOSE_PARAM_NOMINAL, NOSE_PARAM_RANGES,
                           slender_body_nose_table)
from .aerobrakes import (AEROBRAKE_PARAM_NOMINAL, AEROBRAKE_PARAM_RANGES, AerobrakePanelModel,
                         aerobrake_effector, build_aerobrakes_control,
                         screening_aerobrake_table)
from .canard_pair import (BearingMotorEffector, CanardPairEffector,
                          ForceDirectionCommander, PairAeroTable,
                          build_canard_pair_control, build_pair_table)

__all__ = [
    "ControlCommand", "ControlWrench", "FlightState",
    "Commander", "ZeroCommander", "StepCommander", "ConstantCommander",
    "Actuator", "PassthroughActuator", "SecondOrderActuator",
    "Effector", "AeroSurfaceEffector", "RotatingSectionEffector",
    "JetLayout", "JetRow", "JetThrustProfile", "ReactionJetEffector",
    "JetCommander", "JetEvent", "JetTickContext", "NoJetCommander",
    "ReactionJetSystem", "ScheduleJetCommander", "build_reaction_jet_system",
    "JetPulseRequest", "RollAwareJetCommander", "LF_DIRECTIONS",
    "ControlDerivTable", "PANEL_PATTERNS", "fit_derivative_from_sweep",
    "ControlSystem", "build_actuator_from_config",
    "IncrementTable", "IncrementTableEffector",
    "NoseAeroTable", "NoseAloneLoadModel", "build_movable_nose_control",
    "build_nose_table", "generate_nose_increment_table", "movable_nose_effector",
    "placeholder_nose_table", "slender_body_nose_table",
    "AEROBRAKE_PARAM_NOMINAL", "AEROBRAKE_PARAM_RANGES", "AerobrakePanelModel",
    "aerobrake_effector", "build_aerobrakes_control", "screening_aerobrake_table",
    "NOSE_PARAM_NOMINAL", "NOSE_PARAM_RANGES", "screening_nose_table", "PanelIncrementEffector",
    "CanardPairEffector", "PairAeroTable", "build_pair_table",
    "BearingMotorEffector", "ForceDirectionCommander", "build_canard_pair_control",
]
