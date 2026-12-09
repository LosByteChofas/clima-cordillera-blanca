"""Esquemas estrictos (Pydantic v2) de la API de AllpaVoz 3K.

Los modelos de respuesta validan lo que sale del motor agronómico: si una fase futura
(OpenMeteoV15Provider) devolviera una forma distinta, la API falla en voz alta en vez de enviar datos ambiguos.
Convención: tiempos de agricultor en hora de Perú (UTC-5); *_utc siempre en UTC.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

FrostType = Literal["ninguna", "blanca", "negra"]
LevelId = Literal["seguro", "precaucion", "leve", "moderada", "fuerte"]
CropId = Literal["papa_nativa", "maiz_amilaceo", "quinua", "palta"]
CropState = Literal["protegido", "cuidado", "riesgo"]
SowStatus = Literal["sembrar", "cuidado", "esperar", "fuera_campana"]
Quality = Literal["ideal", "aceptable"]
Observation = Literal["helo", "no_helo", "dano_hojas"]
Scenario = Literal["real", "normal", "helada_blanca", "helada_negra"]
CellIJ = tuple[int, int]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- comunes
class SourceInfo(Strict):
    provider: str
    kind: str
    live: bool
    label: str
    detail: str
    scenario: Optional[str] = None
    stale: bool = False
    issued_peru: Optional[str] = None
    model: Optional[str] = None
    checkpoints: Optional[int] = None
    kaggle_score: Optional[float] = None


class Health(Strict):
    status: Literal["ok", "degradado"]
    version: str
    time_utc: str
    time_peru: str
    provider: dict
    horizon_hours: int
    grid_wrf: list[int]
    grid_gfs: list[int]
    variables: list[str]
    layers: list[str]


class District(Strict):
    id: str
    name: str
    lat: float
    lon: float
    alt_m: int
    cell: CellIJ
    cell_alt_m: int
    default_crop: CropId


class Crop(Strict):
    id: CropId
    name: str
    short: str
    crit_c: float
    alt_range: list[int]


class DistrictsOut(Strict):
    districts: list[District]
    crops: list[Crop]


class NightPoint(Strict):
    hour_peru: str
    hour_utc: str
    t_c: float
    rh: float
    in_window: bool
    suspect: bool = False


class NightSummary(Strict):
    label: str
    short: str
    evening_date: str
    weekday: str
    day_month: str
    in_progress: bool
    tmin_c: float
    tmin_k: float
    dewpoint_c: float
    rh_at_min: float
    hours_below_0: int
    hours_below_2: int
    time_of_min_peru: str
    sev: int
    level_id: LevelId
    level_name: str
    frost_type: FrostType
    is_frost: bool
    crop_state: CropState


class Tonight(NightSummary):
    headline: str
    why: str
    badge: str
    window_peru: str
    window_utc: str
    curve: list[NightPoint]


class Preventive(Strict):
    active: bool
    message: str
    since_peru: str
    hours_to_window: int
    invisible: bool


class Action(Strict):
    id: str
    icon: str
    priority: int
    title: str
    detail: str
    when: str


class Conditions(Strict):
    t_c: float
    rh: float
    wind_kmh: float
    wind_ms: float
    vpd_kpa: float


class Window(Strict):
    start_peru: str
    end_peru: str
    day: str
    label: str
    quality: Quality
    wind_max_kmh: float
    start_utc: str
    hours: int
    post_frost: bool = False


class FumigationOut(Strict):
    max_kmh: float
    windows: list[Window]
    best: Optional[Window]
    rule: str
    blocked_now: bool
    wind_now_kmh: float


class PreventiveIrrigation(Strict):
    label: str
    why: str


class IrrigationOut(Strict):
    windows: list[Window]
    best: Optional[Window]
    preventive: Optional[PreventiveIrrigation]
    rule: str


class Labores(Strict):
    fumigation: FumigationOut
    irrigation: IrrigationOut


class Location(Strict):
    district_id: str
    district: str
    lat: float
    lon: float
    town_alt_m: int
    cell: CellIJ
    cell_alt_m: int
    custom: bool


class HomeOut(Strict):
    location: Location
    source: SourceInfo
    generated_at_utc: str
    now_peru: str
    date_peru: str
    tonight: Tonight
    preventive: Preventive
    actions: list[Action]
    nights: list[NightSummary]
    conditions: Conditions
    labores: Labores
    crop: dict
    voice: dict
    outlook: Optional[dict] = None
    downscale: Optional[dict] = None
    reminders: list[dict] = []
    share_text: str = ""


class CropRow(Strict):
    id: str
    name: str
    short: str
    state: str
    label: str
    tmin_c: Optional[float] = None
    when: Optional[str] = None
    headline: str
    sow_status: str
    alt_range: list[int]


class CropsOverviewOut(Strict):
    location: Location
    source: SourceInfo
    crops: list[CropRow]


class Sacks(Strict):
    total: int
    protected: int
    caution: int
    at_risk: int
    cells: int
    radius_km: int
    note: str


class PlanB(Strict):
    cell: CellIJ
    lat: float
    lon: float
    alt_m: int
    tmin_c: float
    gain_c: float
    distance_km: float
    direction: str
    reason: str
    where: str
    alt_delta_m: int


class SowingOut(Strict):
    location: Location
    source: SourceInfo
    crop: dict
    decision: dict
    nights: list[dict]
    sacks: Optional[Sacks]
    plan_b: Optional[PlanB]
    season: dict
    altitude: dict
    disclaimer: str
    voice: dict


class Zone(Strict):
    cell: CellIJ
    where: str
    lat: float
    lon: float
    alt_m: int
    tmin_c: float
    distance_km: float
    direction: str
    slope_deg: float
    why: str


class TopographyOut(Strict):
    location: Location
    source: SourceInfo
    crop_id: CropId
    night_index: Optional[int]
    basis: str
    crop_name: str = ""
    radius_km: int = 18
    criteria: list[str] = Field(default_factory=list)
    no_frost_nearby: bool = False
    nearby_cells: int = 0
    alt_range: list[int] = Field(default_factory=list)
    lats: list[float]
    lons: list[float]
    dem: list[float]
    slope: list[float]
    tpi: list[float]
    risk: list[int]
    tmin: list[float]
    cold_pool: list[int]
    safe: list[Zone]
    safe_kind: Literal["protegida", "menos_expuesta"]
    avoid: list[Zone]
    plan_b: Optional[PlanB]
    counts: dict
    legend: list[dict]
    shape: list[int]


# --------------------------------------------------------------------------- comunidad
class ConfirmIn(Strict):
    district: str = Field(min_length=2, max_length=40)
    observation: Observation
    crop: Optional[CropId] = None
    cell: Optional[CellIJ] = None
    client_id: Optional[str] = Field(default=None, max_length=64)
    created_at_client: Optional[str] = Field(default=None, max_length=40)

    @field_validator("cell")
    @classmethod
    def _cell_ok(cls, v):
        if v is not None and not (0 <= v[0] < 70 and 0 <= v[1] < 35):
            raise ValueError("cell fuera de la grilla 70x35")
        return v


class Tally(Strict):
    district: str
    helo: int
    no_helo: int
    dano_hojas: int
    total: int
    window_hours: int
    demo_included: bool


class ConfirmOut(Strict):
    ok: bool
    duplicate: bool
    replaced: bool = False
    tally: Tally
    message: str
    voice: str


class CommunityOut(Strict):
    tally: Tally
    recent: list[dict]
    note: str


class BulletinOut(Strict):
    district: str
    title: str
    date_peru: str
    text_es: str
    text_qu: str
    sentences_es: list[str]
    sentences_qu: list[str]
    whatsapp: str
    words: int
    est_seconds: int
    qu_disclaimer: str
    community: Tally
    source: SourceInfo


# --------------------------------------------------------------------------- jurado
class HourItem(Strict):
    idx: int
    utc: str
    utc_label: str
    peru_label: str
    peru_date: str
    day_offset: int
    is_pico: bool


class FieldSet(Strict):
    t: list[float]
    rh: list[float]
    u: list[float]
    v: list[float]


class GridCompareOut(Strict):
    source: SourceInfo
    hour: HourItem
    hours: list[HourItem]
    pico_idx: Optional[int]
    now_idx: int
    shape: list[int]
    ia: FieldSet
    gfs: FieldSet
    gfs_native_shape: list[int]
    stats: dict
    resolution_km: dict
    layers: list[str]


class PredictLiveIn(Strict):
    district: Optional[str] = Field(default=None, max_length=40)
    cell: Optional[CellIJ] = None


class PredictLiveOut(Strict):
    ok: bool
    provider: str
    kind: str
    live: bool
    source: str
    detail: str
    latency_ms: float
    stages: dict
    input_shape: list[int]
    output_shape: list[int]
    n_cells: int
    variables: list[str]
    generated_at_utc: str
    summary: dict
    honesty: str
    stored: Optional[dict] = None


class ScenarioIn(Strict):
    scenario: Scenario


class ScenarioOut(Strict):
    scenario: Scenario
    options: list[str]
    note: str
