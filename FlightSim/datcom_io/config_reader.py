"""
datcom_io/config_reader.py
==========================
Czyta plik YAML z konfiguracją rakiety i waliduje dane.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import yaml
except ImportError:
    raise ImportError("Zainstaluj PyYAML: pip install pyyaml")


# ============================================================================
# Dataclasses — reprezentacja konfiguracji
# ============================================================================

@dataclass
class FlightConditions:
    mach:     List[float]
    alpha:    List[float]   # [deg]
    altitude: float = 0.0  # [m]


@dataclass
class Nose:
    type:   str     # ogive | cone | karman | haack
    length: float   # [m]


@dataclass
class Body:
    length:   float
    diameter: float
    nose:     Nose
    boattail:   Optional["Boattail"] = None
    sections_x: Optional[List[float]] = None  # [m] od nosa
    sections_r: Optional[List[float]] = None  # promienie [m]


@dataclass
class Boattail:
    diameter: float          # średnica ogona [m]
    length:   float          # długość zwężenia [m]
    type:     str = "cone"  # cone | ogive


@dataclass
class FinSet:
    name:       str
    count:      int
    position:   float   # x natarcia nasady od nosa [m]
    span:       float
    root_chord: float
    tip_chord:  float
    sweep_le:   float   # [deg]
    thickness:  float = 0.003
    profile:    str   = "hex"
    cant_angle: float = 0.0   # kąt zaklinowania [deg]
    # Obrot zestawu wokol osi [deg] — zmienna projektowa. Panele w DATCOM
    # leza na PHIF = roll_offset + j*360/count (zgodnie z ruchem wskazowek
    # zegara patrzac od tylu do przodu, 0 = gora). 0 -> uklad "+", 45 -> "X".
    # Uzyteczne do ustawienia ogona MIEDZY panelami steru (zestawy "na
    # przemian"), co zmniejsza interferencje wirow steru na ogonie.
    roll_offset: float = 0.0


@dataclass
class ControlSurface:
    """
    Powierzchnia sterowa (np. canardy).

    Geometrycznie zachowuje sie jak FinSet — generator DATCOM zamienia ja na
    dodatkowy $FINSET (patrz missile_datcom_generator._effective_fin_sets),
    bo DATCOM nie ma osobnego pojecia "powierzchni sterowej": kazdy zestaw
    paneli to $FINSETn, a wychylenie zadaje sie przez DELTAn w $DEFLCT.
    """
    name:       str
    count:      int
    position:   float
    span:       float
    root_chord: float
    tip_chord:  float
    sweep_le:   float
    deflection: float = 0.0   # wychylenie referencyjne [deg]
    thickness:  float = 0.002
    profile:    str   = "hex"
    cant_angle: float = 0.0   # canardy zwykle bez zaklinowania
    # Zarezerwowane na przyszlosc — mapowanie kanalow sterowania na panele.
    # v1 uzywa standardowych wzorcow krzyzowych z control/derivatives.py.
    channel_map: Optional[dict] = None
    # Obrot zestawu [deg]. Dla POWIERZCHNI STEROWYCH musi byc 0: wzorce
    # kanalow (control/derivatives.py: PANEL_PATTERNS) zakladaja panele na
    # PHIF = 0/90/180/270. Uklad "X" steru wymaga innego mieszania kanalow.
    roll_offset: float = 0.0
    # Montaz: "body" — na kadlubie (jedna bryla z reszta rakiety);
    # "forward" — na sekcji PRZEDNIEJ rakiety dual-spin (obraca sie na
    # lozysku). Zestawy "forward" NIE wchodza do pasywnej aerodynamiki
    # (deck aero.py) — caly ich wplyw liczy efektor sekcji przedniej.
    mount: str = "body"


@dataclass
class CanardPairConfig:
    """
    Dual-spin z PARA canardow na obracajacej sie glowicy (control_type:
    canard_pair). Oba panele wychylone tak, by dawaly sile nosna w TE SAMA
    strone; kierunek sily w przestrzeni ustawia obrot glowicy silnikiem
    w lozysku.
      mode = "baseline": stale wychylenie deflection_deg, sterowanie tylko
             katem obrotu glowicy,
      mode = "advanced": dodatkowo komendowane wspolne wychylenie pary.
    """
    deflection_deg:   float = 5.0            # stale wychylenie pary (baseline) [deg]
    mode:             str   = "baseline"     # baseline | advanced
    max_deflection_deg: float = 10.0         # limit wychylenia (advanced) [deg]
    motor_max_torque: float = 0.2            # limit momentu silnika w lozysku [N*m]
    # Katy obrotu pary wzgledem pletw ogona do sweepa DATCOM [deg]; okres 90 deg
    # (4 pletwy ogona), wiec 0..75 co 15 wystarcza.
    roll_sweep_deg:   List[float] = field(default_factory=lambda: [0.0, 15.0, 30.0, 45.0, 60.0, 75.0])


@dataclass
class ActuatorConfig:
    """Konfiguracja aktuatora — parsowana z YAML."""
    type:              str   = "zero_order"
    wn:                float = 60.0
    zeta:              float = 0.7
    rate_limit_deg_s:  float = 400.0
    pos_limit_deg:     float = 15.0


@dataclass
class JetRowConfig:
    """Jeden rzad silnikow reaction jets."""
    x:         float          # polozenie osiowe [m od nosa]
    n_engines: int            # silniki rowno po obwodzie
    phase_deg: float = 0.0    # obrot rzedu: kat pierwszego silnika od +Z w strone +Y [deg]


@dataclass
class JetEngineConfig:
    """Silnik reaction jet — ten sam dla wszystkich rzedow."""
    thrust:              float          # ciag nominalny [N]
    burn_time:           float          # czas pracy [s]
    ignition_delay:      float = 0.0    # opoznienie komenda -> zaplon [s]
    tilt_axial_deg:      float = 0.0    # >0: skladowa sily w strone nosa
    tilt_tangential_deg: float = 0.0    # >0: skladowa obwodowa dajaca +roll
    profile:             object = "rectangular"   # albo [[t/t_burn, F/F_nom], ...]


@dataclass
class ReactionJetsConfig:
    """Sterowanie silnikami impulsowymi (control_type: reaction_jets)."""
    rows:            List[JetRowConfig]
    engine:          JetEngineConfig
    radius:          Optional[float] = None    # [m]; None = promien korpusu
    control_rate_hz: Optional[float] = 100.0   # ticki sterownika; None = tylko harmonogram


# Typy sterowania aerodynamicznego POWIERZCHNIAMI — wszystkie obslugiwane tym
# samym efektorem (control/effectors/aero_surface.py), bo roznia sie wylacznie
# tablica pochodnych C*_delta z DATCOM (czyli POLOZENIEM i geometria zestawu):
#   canards — zestaw PRZED srodkiem ciezkosci (destabilizujacy w pitch),
#   tail    — zestaw ZA srodkiem ciezkosci (sterowanie ogonowe, stabilizujacy),
#   wing    — zestaw w okolicy srodka (duze skrzydla sterujace).
# Rozroznienie sluzy walidacji geometrii i czytelnosci konfiguracji; fizyka
# znaku bierze sie z pomiaru DATCOM (patrz nizej, kontrola polozenia).
AERO_SURFACE_CONTROL_TYPES = ("canards", "tail", "wing")
# canard_pair — dual-spin: para canardow na glowicy obracanej silnikiem w lozysku
# movable_nose — ruchomy nos (przegub na podstawie nosa, wychylenie pitch/yaw)
# aerobrakes   — hamulce aerodynamiczne (panele wysuwane niezaleznie: opor
#                wspolny + moment z niesymetrii wysuniecia)
CONTROL_TYPES = ("none", "canards", "tail", "wing", "reaction_jets", "canard_pair",
                 "movable_nose", "aerobrakes")


@dataclass
class AerobrakesConfig:
    """
    Hamulce aerodynamiczne (control_type: aerobrakes): n paneli na obwodzie,
    kazdy wysuwany niezaleznie o kat 0..max_deployment_deg (0 = schowany).
    Opor wspolny hamuje, NIESYMETRIA wysuniecia daje moment pochylajacy /
    odchylajacy (opor na ramieniu promieniowym). Wspolczynniki z tablicy
    JEDNEGO panelu (control/increment_table.py: PanelIncrementEffector),
    plik aero_table (domyslnie datcom_runs/<konf>/aerobrake_panel.npz).

    command_mode:
      mixed     — kanaly (d_pitch, d_yaw, brake): wychylenie panelu i =
                  brake + d_pitch*cos(PHI_i) + d_yaw*sin(PHI_i), przyciete do
                  0..max (d_pitch > 0 wysuwa panel gorny -> nos w gore);
                  kolejnosc jak standardowe kanaly (d_pitch, d_yaw, d_roll),
                  trzeci kanal = opor wspolny,
      per_panel — kanaly brake_1..brake_n (panel i na PHI_i).
    """
    position_x:         float                 # srodek panelu od nosa [m]
    n_panels:           int   = 4
    panel_area:         float = 0.0015        # pole panelu [m^2]
    panel_length:       float = 0.05          # dlugosc panelu (od zawiasu) [m]
    max_deployment_deg: float = 90.0          # pelne wysuniecie [deg]
    cd_plate:           float = 1.2           # Cd plyty (metoda uproszczona)
    roll_offset_deg:    float = 0.0           # PHI panelu 1 (od gory, zgodnie z zegarem od tylu)
    hinge:              str   = "front"       # front: tylna krawedz na zewnatrz; rear: przednia
    command_mode:       str   = "mixed"       # mixed | per_panel
    aero_table:         Optional[str] = None  # sciezka .npz (wzgledem FlightSim)


@dataclass
class MovableNoseConfig:
    """
    Ruchomy nos (control_type: movable_nose): nos wychylany wzgledem kadluba
    na przegubie dwuosiowym (pitch i yaw). Wspolczynniki z DATCOM dla SAMEGO
    nosa w sweepie kata natarcia (DATCOM 97 nie opisuje nosa wygietego —
    przekroje kadluba zawsze sa na osi), patrz control/movable_nose.py.
    """
    hinge_x:            Optional[float] = None   # polozenie przegubu od nosa [m]; None = podstawa nosa
    max_deflection_deg: float = 10.0             # limit wychylenia (stozek, oba kierunki) [deg]
    # Siatka lokalnego kata natarcia nosa dla DATCOM [deg] (nos osiowosymetryczny,
    # wystarcza alfa >= 0; zakres do |alfa rakiety| + max wychylenia z zapasem).
    alpha_sweep_deg: List[float] = field(default_factory=lambda: [
        0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 24.0])
    # Plik tablicy przyrostow (IncrementTable .npz, wzgledem FlightSim);
    # None -> datcom_runs/<konfiguracja>/nose_increments.npz.
    aero_table: Optional[str] = None


@dataclass
class DualSpinSection:
    """Parametry jednej sekcji rakiety dual-spin."""
    mass: float         # [kg]
    Ixx:  float         # moment bezwładności roll [kg·m²]
    xcg:  float         # [m od nosa]
    Clp:  float = 0.0   # tłumienie roll [1/rad] (bezwzgledne; != 0 ma pierwszenstwo)
    # Wlasne charakterystyki roll SEKCJI PRZEDNIEJ (glowicy) — uzywane tylko
    # dla forward, wzgledem wspolczynnikow CALEJ rakiety w tym samym punkcie:
    #   roll_damping_fraction — tlumienie glowicy = frac * Clp rakiety
    #       (gdy Clp == 0); para canardow: ~0.15 z teorii pasowej,
    #   roll_drive_fraction   — moment od niedokladnosci montazu = frac *
    #       napedu rolla rakiety (CLL od zaklinowania, z korekta x4);
    #       znak: + w te sama strone co naped tylu, - przeciwnie,
    #   Cl0                   — dodatkowy staly wspolczynnik napedu [-]
    #       (gdy rakieta nie ma zaklinowania, a niesymetrie trzeba zadac).
    roll_damping_fraction: float = 0.0
    roll_drive_fraction:   float = 0.0
    Cl0:                   float = 0.0

@dataclass
class DualSpinConfig:
    """Konfiguracja dual-spin — opcjonalna."""
    enabled:          bool
    bearing_x:        float          # pozycja łożyska [m od nosa]
    bearing_friction: float          # tarcie [N·m·s]
    forward:          DualSpinSection
    aft:              DualSpinSection

@dataclass
class Mass:
    xcg_ref: float   # [m] od nosa — referencyjne xcg dla DATCOM


@dataclass
class MassState:
    """Parametry masowe w jednym stanie (full lub empty)."""
    mass: float   # [kg]
    xcg:  float   # [m] od nosa
    Iyy:  float   # [kg·m²]
    Ixx:  float   # [kg·m²]


@dataclass
class MassModelConfig:
    """Parametry masowe dla modelu dynamiki."""
    full:  MassState
    empty: MassState


@dataclass
class PropulsionConfig:
    """Konfiguracja układu napędowego z profilem ciągu."""
    thrust_profile:   list   # lista par [t, F]
    nozzle_diameter:  float = 0.0   # [m]

    @property
    def t_ignition(self) -> float:
        return float(self.thrust_profile[0][0])

    @property
    def t_burnout(self) -> float:
        return float(self.thrust_profile[-1][0])

    @property
    def t_burn(self) -> float:
        return self.t_burnout - self.t_ignition


@dataclass
class RocketConfig:
    name:             str
    flight_conditions: FlightConditions
    body:             Body
    fins:             List[FinSet]
    mass:             Mass
    control_surfaces: List[ControlSurface] = field(default_factory=list)
    actuator:         Optional["ActuatorConfig"]   = None
    mass_model:       Optional["MassModelConfig"]  = None
    propulsion:       Optional["PropulsionConfig"] = None
    dual_spin:        Optional["DualSpinConfig"]   = None
    # Typ sterowania z YAML (control_type) — patrz CONTROL_TYPES
    control_type:     str                          = "none"
    reaction_jets:    Optional["ReactionJetsConfig"] = None
    canard_pair:      Optional["CanardPairConfig"]   = None
    movable_nose:     Optional["MovableNoseConfig"]  = None
    aerobrakes:       Optional["AerobrakesConfig"]   = None


# ============================================================================
# Parser
# ============================================================================

def load_config(yaml_path: Path) -> RocketConfig:
    """
    Wczytuje plik YAML i zwraca RocketConfig.

    Parameters
    ----------
    yaml_path : Path
        Ścieżka do pliku .yaml z konfiguracją.
    """
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Plik konfiguracji nie istnieje: {yaml_path}")

    with open(yaml_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # ---- Flight conditions ------------------------------------------- #
    fc_data = data["flight_conditions"]
    fc = FlightConditions(
        mach     = [float(m) for m in fc_data["mach"]],
        alpha    = [float(a) for a in fc_data["alpha"]],
        altitude = float(fc_data.get("altitude", 0.0)),
    )

    # ---- Body --------------------------------------------------------- #
    b_data = data["body"]
    nose   = Nose(
        type   = b_data["nose"]["type"],
        length = float(b_data["nose"]["length"]),
    )
    sections = b_data.get("sections", None)
    bt_data  = b_data.get("boattail", None)
    boattail = Boattail(
        diameter = float(bt_data["diameter"]),
        length   = float(bt_data["length"]),
        type     = bt_data.get("type", "cone"),
    ) if bt_data else None

    body = Body(
        length     = float(b_data["length"]),
        diameter   = float(b_data["diameter"]),
        nose       = nose,
        boattail   = boattail,
        sections_x = [float(x) for x in sections["x"]] if sections else None,
        sections_r = [float(r) for r in sections["r"]] if sections else None,
    )

    # ---- Fins --------------------------------------------------------- #
    fins = []
    for f in data.get("fins", []):
        fins.append(FinSet(
            name       = f.get("name", "fins"),
            count      = int(f["count"]),
            position   = float(f["position"]),
            span       = float(f["span"]),
            root_chord = float(f["root_chord"]),
            tip_chord  = float(f["tip_chord"]),
            sweep_le   = float(f["sweep_le"]),
            thickness  = float(f.get("thickness", 0.003)),
            cant_angle = float(f.get("cant_angle", 0.0)),
            profile    = f.get("profile", "hex"),
            roll_offset= float(f.get("roll_offset", 0.0)),
        ))

    # ---- Control surfaces -------------------------------------------- #
    control = []
    for cs in data.get("control_surfaces", []):
        control.append(ControlSurface(
            name       = cs.get("name", "control"),
            count      = int(cs["count"]),
            position   = float(cs["position"]),
            span       = float(cs["span"]),
            root_chord = float(cs["root_chord"]),
            tip_chord  = float(cs["tip_chord"]),
            sweep_le   = float(cs["sweep_le"]),
            deflection = float(cs.get("deflection", 0.0)),
            thickness  = float(cs.get("thickness", 0.002)),
            profile    = cs.get("profile", "hex"),
            cant_angle = float(cs.get("cant_angle", 0.0)),
            channel_map= cs.get("channel_map", None),
            roll_offset= float(cs.get("roll_offset", 0.0)),
            mount      = str(cs.get("mount", "body")).strip().lower(),
        ))
        if control[-1].mount not in ("body", "forward"):
            raise ValueError(f"{yaml_path.name}: control_surfaces '{control[-1].name}': "
                             f"mount={control[-1].mount!r} (dozwolone: body, forward)")
        if abs(control[-1].roll_offset % 360.0) > 1e-9:
            raise ValueError(
                f"{yaml_path.name}: control_surfaces '{control[-1].name}': "
                f"roll_offset={control[-1].roll_offset} nieobslugiwany dla "
                f"powierzchni sterowych — wzorce kanalow pitch/yaw/roll "
                f"(control/derivatives.py) zakladaja panele na 0/90/180/270 deg. "
                f"Obracaj zestaw PASYWNY (fins: roll_offset), np. ogon o 45 deg.")

    # ---- Actuator ------------------------------------------------------ #
    act_data = data.get("actuator", None)
    actuator_cfg = None
    if act_data is not None:
        actuator_cfg = ActuatorConfig(
            type             = str(act_data.get("type", "zero_order")),
            wn               = float(act_data.get("wn", 60.0)),
            zeta             = float(act_data.get("zeta", 0.7)),
            rate_limit_deg_s = float(act_data.get("rate_limit_deg_s", 400.0)),
            pos_limit_deg    = float(act_data.get("pos_limit_deg", 15.0)),
        )

    # ---- Reaction jets (opcjonalne) ------------------------------------ #
    reaction_jets = _parse_reaction_jets(data.get("reaction_jets", None))

    # ---- Typ sterowania ------------------------------------------------ #
    # Jawny klucz control_type; bez niego zgadujemy z obecnych sekcji, zeby
    # starsze pliki (canardy bez klucza) dzialaly bez zmian.
    control_type = data.get("control_type", None)
    if control_type is None:
        control_type = ("canards" if control else
                        "reaction_jets" if reaction_jets is not None else "none")
    control_type = str(control_type).strip().lower()
    if control_type not in CONTROL_TYPES:
        raise ValueError(f"{yaml_path.name}: nieznany control_type {control_type!r} "
                         f"(dozwolone: {', '.join(CONTROL_TYPES)})")
    # Sterowanie powierzchniami (canards/tail/wing) — wszystkie wymagaja
    # control_surfaces; obsluguje je ten sam efektor, roznica to POLOZENIE.
    if control_type in AERO_SURFACE_CONTROL_TYPES and not control:
        raise ValueError(f"{yaml_path.name}: control_type: {control_type} wymaga "
                         f"sekcji control_surfaces")
    if control_type == "reaction_jets" and reaction_jets is None:
        raise ValueError(f"{yaml_path.name}: control_type: reaction_jets wymaga sekcji reaction_jets")

    # Kontrola polozenia zestawu sterowego wzgledem srodka ciezkosci. NIE jest
    # bledem (fizyka znaku bierze sie z DATCOM), ale rozjazd typu z geometria to
    # najczestsze zrodlo pomylki — ostrzegamy glosno. Canardy musza byc PRZED
    # xcg, ogon ZA; skrzydlo ~ w okolicy (bez twardego warunku).
    if control_type in AERO_SURFACE_CONTROL_TYPES and control:
        xcg_ref = float(data["mass"]["xcg_ref"])
        # srodek nacisku zestawu ~ natarcie nasady + 1/4 ciеciwy (przyblizenie)
        for cs in control:
            x_mac = cs.position + 0.25 * cs.root_chord
            if control_type == "canards" and x_mac >= xcg_ref:
                print(f"[config] OSTRZEZENIE {yaml_path.name}: canard '{cs.name}' "
                      f"(x~{x_mac:.3f} m) jest ZA xcg={xcg_ref:.3f} m — to nie "
                      f"canard tylko sterowanie ogonowe. Sprawdz control_type.")
            if control_type == "tail" and x_mac <= xcg_ref:
                print(f"[config] OSTRZEZENIE {yaml_path.name}: ster ogonowy '{cs.name}' "
                      f"(x~{x_mac:.3f} m) jest PRZED xcg={xcg_ref:.3f} m — to nie "
                      f"ogon tylko canard. Sprawdz control_type.")

    # ---- Mass --------------------------------------------------------- #
    mass = Mass(xcg_ref=float(data["mass"]["xcg_ref"]))

    # ---- Mass model -------------------------------------------------- #
    mm_data    = data.get("mass_model", None)
    mass_model = None
    if mm_data:
        def parse_state(s):
            return MassState(
                mass = float(s["mass"]),
                xcg  = float(s["xcg"]),
                Iyy  = float(s["Iyy"]),
                Ixx  = float(s["Ixx"]),
            )
        mass_model = MassModelConfig(
            full  = parse_state(mm_data["full"]),
            empty = parse_state(mm_data["empty"]),
        )

    # ---- Propulsion -------------------------------------------------- #
    prop_data  = data.get("propulsion", None)
    propulsion = None
    if prop_data:
        propulsion = PropulsionConfig(
            thrust_profile  = [[float(t), float(f)] for t, f in prop_data["thrust_profile"]],
            nozzle_diameter = float(prop_data.get("nozzle_diameter", 0.0)),
        )

    # ---- Dual-spin (opcjonalne) ----------------------------------------- #
    ds_data   = data.get("dual_spin", None)
    dual_spin = None
    if ds_data is not None:
        dual_spin = DualSpinConfig(
            enabled          = bool(ds_data.get("enabled", False)),
            bearing_x        = float(ds_data.get("bearing_x", 0.0)),
            bearing_friction = float(ds_data.get("bearing_friction", 0.0)),
            forward = DualSpinSection(
                mass = float(ds_data["forward"]["mass"]),
                Ixx  = float(ds_data["forward"]["Ixx"]),
                xcg  = float(ds_data["forward"]["xcg"]),
                Clp  = float(ds_data["forward"].get("Clp", 0.0)),
                roll_damping_fraction = float(ds_data["forward"].get("roll_damping_fraction", 0.0)),
                roll_drive_fraction   = float(ds_data["forward"].get("roll_drive_fraction", 0.0)),
                Cl0  = float(ds_data["forward"].get("Cl0", 0.0)),
            ),
            aft = DualSpinSection(
                mass = float(ds_data["aft"]["mass"]),
                Ixx  = float(ds_data["aft"]["Ixx"]),
                xcg  = float(ds_data["aft"]["xcg"]),
                Clp  = float(ds_data["aft"].get("Clp", 0.0)),
            ),
        )

    # ---- Para canardow na glowicy dual-spin (opcjonalne) ------------- #
    canard_pair = None
    cp_data = data.get("canard_pair", None)
    if cp_data is not None:
        canard_pair = CanardPairConfig(
            deflection_deg     = float(cp_data.get("deflection_deg", 5.0)),
            mode               = str(cp_data.get("mode", "baseline")).strip().lower(),
            max_deflection_deg = float(cp_data.get("max_deflection_deg", 10.0)),
            motor_max_torque   = float(cp_data.get("motor_max_torque", 0.2)),
            roll_sweep_deg     = [float(v) for v in cp_data.get(
                "roll_sweep_deg", [0.0, 15.0, 30.0, 45.0, 60.0, 75.0])],
        )
        if canard_pair.mode not in ("baseline", "advanced"):
            raise ValueError(f"{yaml_path.name}: canard_pair.mode={canard_pair.mode!r} "
                             f"(dozwolone: baseline, advanced)")

    # ---- Ruchomy nos (opcjonalne) -------------------------------------- #
    movable_nose = None
    mn_data = data.get("movable_nose", None)
    if mn_data is not None:
        hx = mn_data.get("hinge_x", None)
        movable_nose = MovableNoseConfig(
            hinge_x            = float(hx) if hx is not None else float(body.nose.length),
            max_deflection_deg = float(mn_data.get("max_deflection_deg", 10.0)),
            alpha_sweep_deg    = [float(a) for a in mn_data.get(
                "alpha_sweep_deg", MovableNoseConfig().alpha_sweep_deg)],
            aero_table         = mn_data.get("aero_table", None),
        )
        if abs(movable_nose.hinge_x - body.nose.length) > 1e-6:
            raise ValueError(
                f"{yaml_path.name}: movable_nose.hinge_x={movable_nose.hinge_x} — obslugiwany "
                f"jest tylko przegub na podstawie nosa (x = {body.nose.length}); nos czesciowo "
                f"sztywny wymaga innego decka DATCOM.")
        if min(movable_nose.alpha_sweep_deg) < 0 or len(movable_nose.alpha_sweep_deg) > 20:
            raise ValueError(f"{yaml_path.name}: movable_nose.alpha_sweep_deg: wartosci >= 0, "
                             f"najwyzej 20 (limit DATCOM)")
    if control_type == "movable_nose" and movable_nose is None:
        raise ValueError(f"{yaml_path.name}: control_type: movable_nose wymaga sekcji movable_nose")

    # ---- Hamulce aerodynamiczne (opcjonalne) --------------------------- #
    aerobrakes = None
    ab_data = data.get("aerobrakes", None)
    if ab_data is not None:
        aerobrakes = AerobrakesConfig(
            position_x         = float(ab_data["position_x"]),
            n_panels           = int(ab_data.get("n_panels", 4)),
            panel_area         = float(ab_data.get("panel_area", 0.0015)),
            max_deployment_deg = float(ab_data.get("max_deployment_deg", 90.0)),
            cd_plate           = float(ab_data.get("cd_plate", 1.2)),
            panel_length       = float(ab_data.get("panel_length", 0.05)),
            roll_offset_deg    = float(ab_data.get("roll_offset_deg", 0.0)),
            hinge              = str(ab_data.get("hinge", "front")),
            command_mode       = str(ab_data.get("command_mode", "mixed")),
            aero_table         = ab_data.get("aero_table", None),
        )
        if aerobrakes.n_panels < 1 or aerobrakes.panel_area <= 0.0 or aerobrakes.panel_length <= 0.0:
            raise ValueError(f"{yaml_path.name}: aerobrakes: n_panels >= 1, panel_area > 0 "
                             f"i panel_length > 0")
        if aerobrakes.hinge not in ("front", "rear"):
            raise ValueError(f"{yaml_path.name}: aerobrakes.hinge musi byc 'front' albo 'rear'")
        if aerobrakes.command_mode not in ("mixed", "per_panel"):
            raise ValueError(f"{yaml_path.name}: aerobrakes.command_mode musi byc "
                             f"'mixed' albo 'per_panel'")
        if not (0.0 < aerobrakes.position_x < body.length):
            raise ValueError(f"{yaml_path.name}: aerobrakes.position_x={aerobrakes.position_x} "
                             f"poza kadlubem (0..{body.length} m)")
        if aerobrakes.max_deployment_deg <= 0.0:
            raise ValueError(f"{yaml_path.name}: aerobrakes.max_deployment_deg musi byc > 0")
    if control_type == "aerobrakes" and aerobrakes is None:
        raise ValueError(f"{yaml_path.name}: control_type: aerobrakes wymaga sekcji aerobrakes")

    # Montaz na glowicy wymaga dual-spin i polozenia PRZED lozyskiem.
    fwd = [cs for cs in control if cs.mount == "forward"]
    if fwd:
        if dual_spin is None or not dual_spin.enabled:
            raise ValueError(f"{yaml_path.name}: mount: forward wymaga sekcji dual_spin (enabled: true)")
        for cs in fwd:
            if cs.position + cs.root_chord > dual_spin.bearing_x:
                raise ValueError(
                    f"{yaml_path.name}: '{cs.name}' (x {cs.position:.3f}-"
                    f"{cs.position + cs.root_chord:.3f} m) siega za lozysko "
                    f"bearing_x={dual_spin.bearing_x:.3f} m — nie moze byc na glowicy.")
    if control_type == "canard_pair":
        if canard_pair is None:
            raise ValueError(f"{yaml_path.name}: control_type: canard_pair wymaga sekcji canard_pair")
        if len(fwd) != 1 or fwd[0].count != 2:
            raise ValueError(f"{yaml_path.name}: canard_pair wymaga dokladnie jednego zestawu "
                             f"control_surfaces z count: 2 i mount: forward")

    return RocketConfig(
        name              = data.get("name", yaml_path.stem),
        flight_conditions = fc,
        body              = body,
        fins              = fins,
        mass              = mass,
        control_surfaces  = control,
        actuator          = actuator_cfg,
        mass_model        = mass_model,
        dual_spin         = dual_spin,
        propulsion        = propulsion,
        control_type      = control_type,
        reaction_jets     = reaction_jets,
        canard_pair       = canard_pair,
        movable_nose      = movable_nose,
        aerobrakes        = aerobrakes,
    )


def _parse_reaction_jets(rj) -> Optional[ReactionJetsConfig]:
    """Sekcja reaction_jets z YAML -> ReactionJetsConfig (z walidacja)."""
    if rj is None:
        return None
    rows_data = rj.get("rows", None)
    if not rows_data:
        raise ValueError("reaction_jets: wymagana niepusta lista 'rows'")
    rows = []
    for i, r in enumerate(rows_data):
        if "x" not in r or "n_engines" not in r:
            raise ValueError(f"reaction_jets.rows[{i}]: wymagane pola 'x' i 'n_engines'")
        rows.append(JetRowConfig(
            x         = float(r["x"]),
            n_engines = int(r["n_engines"]),
            phase_deg = float(r.get("phase_deg", 0.0)),
        ))
    e = rj.get("engine", None)
    if not e or "thrust" not in e or "burn_time" not in e:
        raise ValueError("reaction_jets.engine: wymagane pola 'thrust' i 'burn_time'")
    profile = e.get("profile", "rectangular")
    if not isinstance(profile, str):
        profile = [[float(a), float(b)] for a, b in profile]
    engine = JetEngineConfig(
        thrust              = float(e["thrust"]),
        burn_time           = float(e["burn_time"]),
        ignition_delay      = float(e.get("ignition_delay", 0.0)),
        tilt_axial_deg      = float(e.get("tilt_axial_deg", 0.0)),
        tilt_tangential_deg = float(e.get("tilt_tangential_deg", 0.0)),
        profile             = profile,
    )
    rate = rj.get("control_rate_hz", 100.0)
    radius = rj.get("radius", None)
    return ReactionJetsConfig(
        rows            = rows,
        engine          = engine,
        radius          = None if radius is None else float(radius),
        control_rate_hz = None if rate is None else float(rate),
    )
