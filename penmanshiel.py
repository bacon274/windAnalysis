"""Penmanshiel data access, event flags and healthy-operation mask.

Reads the Parquet files written by `penmanshiel_process.py` (data/Penmanshiel/). Flags are kept as separate
boolean columns so an analysis can choose which ones to exclude; `healthy_mask` combines a chosen set.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import dotenv_values

DATA_DIR = Path(__file__).resolve().parent / "data" / "Penmanshiel"
ENV_FILE = Path(__file__).resolve().parent / ".env"
SPLIT_NAMES = ("reference", "training", "test")
RATED_POWER = 2050.0
COMMERCIAL_OPERATION = pd.Timestamp("2016-09-01")
SLOT = pd.Timedelta(minutes=10)


def load_split(path=ENV_FILE) -> dict:
    """Time split {name: (start, end)} as "YYYY-MM-DD" strings (start inclusive, end exclusive), read from
    PENMANSHIEL_<NAME>_START / _END in the repo's .env file."""
    env = dotenv_values(path)
    keys = [f"PENMANSHIEL_{n.upper()}_{b}" for n in SPLIT_NAMES for b in ("START", "END")]
    missing = [k for k in keys if not env.get(k)]
    if missing:
        raise KeyError(f"{path} is missing {', '.join(missing)}")
    split = {n: (env[f"PENMANSHIEL_{n.upper()}_START"], env[f"PENMANSHIEL_{n.upper()}_END"]) for n in SPLIT_NAMES}
    for n, (a, b) in split.items():
        if pd.Timestamp(a) >= pd.Timestamp(b):
            raise ValueError(f"{n}: start {a} is not before end {b}")
    return split


SPLIT = load_split()

# Plain-English labels for the signals used in the analysis.
SIGNAL_LABELS = {
    "wind_speed": "Wind speed",
    "power": "Active power",
    "rotor_speed": "Rotor speed",
    "generator_rpm": "Generator speed",
    "blade_angle_pitch_position_a": "Blade pitch angle",
    "nacelle_ambient_temperature": "Ambient temperature",
    "nacelle_temperature": "Nacelle temperature",
    "front_bearing_temperature": "Gearbox bearing 1 (axle bearing 1)",
    "rear_bearing_temperature": "Gearbox bearing 2 (axle bearing 2)",
    "gear_oil_temperature": "Gearbox oil (sump)",
    "gear_oil_inlet_temperature": "Gearbox oil inlet",
    "generator_bearing_front_temperature": "Generator bearing, drive end",
    "generator_bearing_rear_temperature": "Generator bearing, non-drive end",
    "stator_temperature_1": "Generator stator winding",
    "rotor_bearing_temp": "Main (rotor) bearing",
    "turbine_power_setpoint": "Power setpoint",
}

# Physically plausible ranges; values outside are treated as sensor errors.
PLAUSIBLE = {
    "wind_speed": (0, 40),
    "power": (-50, RATED_POWER * 1.1),
    "rotor_speed": (0, 20),
    "generator_rpm": (0, 2000),
    "blade_angle_pitch_position_a": (-5, 95),
    "nacelle_ambient_temperature": (-25, 40),
    "nacelle_temperature": (-20, 50),
    "front_bearing_temperature": (-20, 110),
    "rear_bearing_temperature": (-20, 110),
    "gear_oil_temperature": (-20, 90),
    "gear_oil_inlet_temperature": (-20, 90),
    "generator_bearing_front_temperature": (-20, 110),
    "generator_bearing_rear_temperature": (-20, 110),
    "stator_temperature_1": (-20, 160),
    "rotor_bearing_temp": (-20, 90),
}


# ---------------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------------

def load_turbines() -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "turbines.parquet")


def load_scada(turbines, columns, start=None, end=None, dtype="float32") -> pd.DataFrame:
    """Long frame (turbine_id, time_stamp, *columns) for the given turbines, sorted by turbine then time."""
    filters = []
    if start is not None:
        filters.append(("time_stamp", ">=", pd.Timestamp(start)))
    if end is not None:
        filters.append(("time_stamp", "<", pd.Timestamp(end)))
    frames = []
    for t in turbines:
        d = pd.read_parquet(DATA_DIR / "scada" / f"{t}.parquet", columns=["time_stamp", *columns],
                            filters=filters or None)
        d[columns] = d[columns].astype(dtype)
        d.insert(0, "turbine_id", np.int8(t))
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def load_status(turbines) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(DATA_DIR / "status" / f"{t}.parquet") for t in turbines],
                     ignore_index=True)


# ---------------------------------------------------------------------------------------------------------
# Flags from the status log
# ---------------------------------------------------------------------------------------------------------

# Warning codes that reduce output (treated as a derate rather than an alarm).
POWER_REDUCED_CODES = {9000, 3220}  # P output externally reduced; Reduced power converter
# Warning codes unrelated to drivetrain condition or output: obstacle light, clock sync, comms, control-box
# heating/fans, pitch battery charge cycles. They can last weeks, so excluding them costs a lot of data.
BENIGN_WARNING_CODES = {5000, 7324, 8400, 7057, 4607, 716, 717, 718}

# Stop events grouped by service-contract category (as exported by Greenbyte). "Turbine fault" is the class used
# for fault labels; the others are deliberate, grid-side or environmental stops.
STOP_GROUPS = {
    "Turbine fault": ["Generator and Converter errors (20)", "Pitch errors (18)", "Mechanical error (23)",
                      "Electrical error (24)", "Sensor error (21)", "Temperature error (22)",
                      "Controller error of the WP3100 (16)", "Repeated error  (25)"],
    "Other Stops":   ["Safety chain (13)", "Safety stop of WEC (15)", "Emergency stop switch (Converter) (12)",
                          "Emergency stop switch (Nacelle) (11)", "WEC Shutdown (1)", "Overspeed (14)"],
    "Manual / service": ["Manual stop (service)  (9)"],
    "Remote / park stop": ["Remote stop (30)"],
    "Grid": ["External stop (grid) (4)"],
    "Environment": ["External stop (low wind speed)  (5)", "External stop (climate) (6)"],
    "Operating state": ["Operating states  (28)", "Warnings (27)"],
}
TURBINE_FAULT_CATEGORIES = STOP_GROUPS["Turbine fault"]

# Vote-based confidence of turbine-fault stops (eda_penmanshiel.ipynb, "A simple vote-based confidence score"):
# -1 if at least FARM_MIN_OTHERS other turbines stopped within FARM_WINDOW, +1 if a manual/service stop follows on
# the same turbine within SERVICE_DAYS, +1 if the row has an operator comment. Score -1 -> Low, 0 -> Medium, >= 1 -> High.
FARM_WINDOW = pd.Timedelta(minutes=10)
FARM_MIN_OTHERS = 3
SERVICE_DAYS = 7
CONFIDENCE_LEVELS = {1: "Low", 2: "Medium", 3: "High"}


def fault_stop_confidence(status: pd.DataFrame, start=COMMERCIAL_OPERATION) -> pd.DataFrame:
    """Turbine-fault Stop rows from `start` with their votes, score, confidence rank (1-3) and level (Low/Medium/High).

    Farm-wide coincidence counts Stops of any class on other turbines; service follow-up counts Stops in the
    "Manual / service" class. The index is that of `status`.
    """
    st = status[status["status"] == "Stop"]
    if start is not None:
        st = st[st["timestamp_start"] >= pd.Timestamp(start)]
    cat = st["service_contract_category"].astype(str)
    fs = st[cat.isin(TURBINE_FAULT_CATEGORIES)].copy()

    order = st.sort_values("timestamp_start")
    ts, tid = order["timestamp_start"].to_numpy(), order["turbine_id"].to_numpy()
    lo = np.searchsorted(ts, (fs["timestamp_start"] - FARM_WINDOW).to_numpy())
    hi = np.searchsorted(ts, (fs["timestamp_start"] + FARM_WINDOW).to_numpy(), "right")
    fs["other_turbines"] = [len(set(tid[a:b]) - {t}) for a, b, t in zip(lo, hi, fs["turbine_id"])]

    svc = st[cat.isin(STOP_GROUPS["Manual / service"])]
    fs["service_after"] = False
    for t, idx in fs.groupby("turbine_id").groups.items():
        s = np.sort(svc.loc[svc["turbine_id"] == t, "timestamp_start"].to_numpy())
        times = fs.loc[idx, "timestamp_start"].to_numpy()
        fs.loc[idx, "service_after"] = (np.searchsorted(s, times + np.timedelta64(SERVICE_DAYS, "D"), "right")
                                        > np.searchsorted(s, times))

    fs["farm_vote"] = -(fs["other_turbines"] >= FARM_MIN_OTHERS).astype(int)
    fs["service_vote"] = fs["service_after"].astype(int)
    fs["comment_vote"] = fs["comment"].notna().astype(int)
    fs["vote_score"] = fs["farm_vote"] + fs["service_vote"] + fs["comment_vote"]
    fs["confidence_rank"] = np.select([fs["vote_score"] <= -1, fs["vote_score"] == 0], [1, 2], 3)
    fs["confidence"] = fs["confidence_rank"].map(CONFIDENCE_LEVELS)
    return fs


# Each flag is a rule on timed status rows (rows with an end time). A 10-minute slot gets the flag if any
# matching event overlaps it.
STATUS_FLAG_RULES = {
    "stop": lambda s: s["status"] == "Stop",
    "warning": lambda s: (s["status"] == "Warning") & ~s["code"].isin(POWER_REDUCED_CODES | BENIGN_WARNING_CODES),
    "warning_benign": lambda s: (s["status"] == "Warning") & s["code"].isin(BENIGN_WARNING_CODES),
    "power_reduced": lambda s: (s["status"] == "Warning") & s["code"].isin(POWER_REDUCED_CODES),
    "curtailment": lambda s: s["status"] == "Curtailment",
    "communication": lambda s: s["status"] == "Communication",
    "forced_outage": lambda s: s["iec_category"] == "Forced outage",
    "maintenance": lambda s: (s["iec_category"] == "Scheduled Maintenance")
                             | (s["service_contract_category"] == "Manual stop (service)  (9)"),
    "derate": lambda s: s["iec_category"] == "Partial Performance",
    "requested_shutdown": lambda s: s["iec_category"] == "Requested Shutdown",
    "technical_standby": lambda s: s["iec_category"] == "Technical Standby",
    "electrical_spec": lambda s: s["iec_category"] == "Out of Electrical Specification",
}


def _mark_intervals(times: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Boolean per slot [t, t+10 min): True if it overlaps any interval [start, end)."""
    slot_end = times + SLOT.to_timedelta64()
    i0 = np.searchsorted(slot_end, starts, side="right")  # first slot ending after the start
    i1 = np.searchsorted(times, ends, side="left")        # first slot starting at/after the end
    diff = np.zeros(len(times) + 1, dtype=np.int32)
    keep = i1 > i0
    np.add.at(diff, i0[keep], 1)
    np.add.at(diff, i1[keep], -1)
    return np.cumsum(diff[:-1]) > 0


def iec_state(scada: pd.DataFrame, status: pd.DataFrame) -> pd.Series:
    """IEC category in force at the start of each 10-minute slot: that of the last status entry with a category
    starting at or before it (non-Full-Performance wins ties). NaN before a turbine's first entry. `scada` needs
    turbine_id and time_stamp."""
    log = status[status["iec_category"].notna()]
    out = np.full(len(scada), None, dtype=object)
    for t, rows in scada.groupby("turbine_id", sort=False).indices.items():
        ev = log[log["turbine_id"] == t].assign(fp=lambda d: d["iec_category"] == "Full Performance")
        ev = ev.sort_values(["timestamp_start", "fp"], ascending=[True, False], kind="stable")
        if not len(ev):
            continue
        i = np.searchsorted(ev["timestamp_start"].to_numpy(), scada["time_stamp"].to_numpy()[rows], side="right") - 1
        cats = ev["iec_category"].astype(str).to_numpy()[np.maximum(i, 0)]
        out[rows] = np.where(i >= 0, cats, None)
    return pd.Series(out, index=scada.index, name="iec_state")


def full_performance_mask(scada: pd.DataFrame, status: pd.DataFrame) -> pd.Series:
    """True for 10-minute slots [t, t+10 min) the status log puts entirely in IEC "Full Performance".

    The IEC category is treated as a state: every status entry with a category sets the turbine's state from its
    start time until the next such entry (from 2018 most entries, e.g. "Mains operation", are instants without
    an end time). A slot qualifies when
      - the state at its start is Full Performance,
      - no entry of another category starts inside it, and
      - no timed entry of another category (a stop, derate, low-wind spell, ...) overlaps it.
    Entries without an IEC category (most warnings) are ignored. At equal start times a non-Full-Performance
    entry wins. `scada` needs turbine_id and time_stamp.
    """
    log = status[status["iec_category"].notna()]
    out = np.zeros(len(scada), dtype=bool)
    slot = SLOT.to_timedelta64()
    for t, rows in scada.groupby("turbine_id", sort=False).indices.items():
        times = scada["time_stamp"].to_numpy()[rows]
        ev = log[log["turbine_id"] == t].assign(fp=lambda d: d["iec_category"] == "Full Performance")
        ev = ev.sort_values(["timestamp_start", "fp"], ascending=[True, False], kind="stable")
        starts, fp = ev["timestamp_start"].to_numpy(), ev["fp"].to_numpy()
        i = np.searchsorted(starts, times, side="right") - 1          # last entry starting at/before t
        state_fp = (i >= 0) & fp[np.maximum(i, 0)] if len(starts) else np.zeros(len(times), bool)
        other_starts = starts[~fp]
        changes = (np.searchsorted(other_starts, times + slot, side="left")
                   - np.searchsorted(other_starts, times, side="right")) > 0
        timed = ev[~ev["fp"] & ev["timestamp_end"].notna()]
        overlap = _mark_intervals(times, timed["timestamp_start"].to_numpy(), timed["timestamp_end"].to_numpy())
        out[rows] = state_fp & ~changes & ~overlap
    return pd.Series(out, index=scada.index, name="full_performance")


def status_flags(scada: pd.DataFrame, status: pd.DataFrame, rules=None, post_event: pd.Timedelta = None,
                 post_event_flags=("stop", "forced_outage", "maintenance", "requested_shutdown")) -> pd.DataFrame:
    """One boolean column per rule, aligned with `scada` rows (needs turbine_id, time_stamp; sorted per turbine).

    `post_event` extends the listed flags by this long after each event ends (as `post_event`), because
    component temperatures take time to settle after a stop.
    """
    rules = rules or STATUS_FLAG_RULES
    timed = status[status["timestamp_end"].notna()]
    out = {name: np.zeros(len(scada), dtype=bool) for name in rules}
    if post_event is not None:
        out["post_event"] = np.zeros(len(scada), dtype=bool)
    for t, rows in scada.groupby("turbine_id", sort=False).indices.items():
        times = scada["time_stamp"].to_numpy()[rows]
        ev = timed[timed["turbine_id"] == t]
        for name, rule in rules.items():
            e = ev[rule(ev).fillna(False).to_numpy(bool)]
            out[name][rows] = _mark_intervals(times, e["timestamp_start"].to_numpy(), e["timestamp_end"].to_numpy())
        if post_event is not None:
            e = ev[np.any([rules[f](ev).fillna(False).to_numpy(bool) for f in post_event_flags], axis=0)]
            ends = e["timestamp_end"].to_numpy()
            out["post_event"][rows] = _mark_intervals(times, ends, ends + post_event.to_timedelta64())
    return pd.DataFrame(out, index=scada.index)


# ---------------------------------------------------------------------------------------------------------
# Flags from the SCADA values
# ---------------------------------------------------------------------------------------------------------

def scada_flags(scada: pd.DataFrame, required, min_power=20.0, min_rotor_speed=5.0,
                derate_wind_speed=11.0, derate_setpoint_fraction=0.95) -> pd.DataFrame:
    """SCADA-based flags.

    - commissioning: before commercial operation (2016-09-01)
    - not_running: power <= min_power or rotor speed <= min_rotor_speed
    - derate_setpoint: setpoint below derate_setpoint_fraction x rated while wind is above derate_wind_speed
      (the setpoint follows the power curve at low wind, so it only indicates a derate near rated wind)
    - missing: any `required` signal is NaN
    - out_of_range: any signal outside PLAUSIBLE
    """
    f = pd.DataFrame(index=scada.index)
    f["commissioning"] = scada["time_stamp"] < COMMERCIAL_OPERATION
    f["not_running"] = ~((scada["power"] > min_power) & (scada["rotor_speed"] > min_rotor_speed))
    if "turbine_power_setpoint" in scada:
        f["derate_setpoint"] = ((scada["turbine_power_setpoint"] < derate_setpoint_fraction * RATED_POWER)
                                & (scada["wind_speed"] > derate_wind_speed)).fillna(False)
    f["missing"] = scada[list(required)].isna().any(axis=1)
    oor = np.zeros(len(scada), dtype=bool)
    for col, (lo, hi) in PLAUSIBLE.items():
        if col in scada:
            v = scada[col]
            oor |= (v.notna() & ((v < lo) | (v > hi))).to_numpy()
    # Temperature sensors report exactly 0.0 when they drop out.
    for col in scada.columns:
        if "temp" in col:
            oor |= (scada[col] == 0).to_numpy()
    f["out_of_range"] = oor
    return f


def healthy_mask(flags: pd.DataFrame, exclude) -> pd.Series:
    """True where none of the `exclude` flags is set."""
    return ~flags[list(exclude)].any(axis=1)


def period_of(times: pd.Series, split: dict) -> pd.Series:
    """Label each timestamp with the split it falls in ({name: (start, end)}, end exclusive), else 'none'."""
    out = pd.Series("none", index=times.index, dtype=object)
    for name, (start, end) in split.items():
        out[(times >= pd.Timestamp(start)) & (times < pd.Timestamp(end))] = name
    return pd.Categorical(out, categories=[*split, "none"])
