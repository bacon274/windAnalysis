# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

windAnalysis is a test bed for developing and comparing fault detection algorithms on wind turbine data (e.g. SCADA / sensor time series). The repository is at an early stage; update this file as structure and conventions are established.

## Stack

- **Environment:** venv
- **Language:** Python
- **Modelling:** PyTorch
- **Visualisation:** seaborn and matplotlib

## Environment commands

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Add new dependencies to `requirements.txt`. The only Python installed is 3.13 on an Intel Mac, and pip has no PyTorch wheel for that combination (the last Intel-macOS release is torch 2.2.2, which needs Python <=3.12 and numpy<2), so torch is commented out until a Python 3.12 venv is set up.

## Data

Dataset: "CARE to Compare" (Fraunhofer IEE) via Kaggle `azizkasimov/wind-turbine-scada-data-for-early-fault-detection`. Three wind farms (A, B, C; 86 / 257 / 957 features), 95 datasets, 10-minute SCADA data.

```bash
python data_process.py --farms A        # download + convert to data/<farm>/...parquet (Farm C is ~17 GB CSV)
```

- `data_process.py` downloads files individually via `kagglehub` (cached in `~/.cache/kagglehub`) and writes `data/<farm>/event_info.parquet`, `feature_description.parquet` and `datasets/<event_id>.parquet`.
- The Kaggle upload holds two **different** releases: semicolon-separated originals (newer; event_info has an `asset` column) and `comma_*` copies (older, different timestamps/values/status codes). Only the semicolon files are used; never mix the two.
- `loaders.py` is the read API (`load_event`, `load_event_info`, `split_train_test`, `sensor_columns`, ...).
- Each dataset is one turbine: a `train` year followed by a `prediction` period containing one event. For anomaly events, rows with `id` between `event_start_id` and `event_end_id` are the fault window (`is_anomaly`). `status_type_id` 0 and 2 are normal operation (`is_normal_status`).

## Design intent

As a test bed, the code should make it easy to run several fault detection algorithms against the same data and compare them on equal terms. Favour keeping these concerns separate:

- data loading / preprocessing of turbine data
- the detection algorithms themselves (classical baselines and PyTorch models)
- evaluation (shared metrics, so results across algorithms are comparable)
- plotting of signals, detections, and results

### Penmanshiel (second dataset)

14 Senvion MM82 turbines (no T03), Greenbyte 10-minute SCADA + status logs, 2016-06 to 2023-12 (T01-T10 have no data for 2023-01). Raw CSVs are downloaded manually into `data/Penmanshiel/Penmanshiel_SCADA_*/`. No fault labels; the status log is the event record.

```bash
python penmanshiel_process.py                 # -> data/Penmanshiel/scada/<turbine_id>.parquet, status/<turbine_id>.parquet,
                                              #    feature_description.parquet, turbines.parquet (~20 min)
```

Columns are snake_case (`wind_speed_std`); `feature_description.parquet` maps them to the original labels and units. Quirks (duplicate rows in the 2023-02 export, status rows without an end time) are documented in the script's docstring.

- Gearbox temperatures (axle bearings, gear oil, gear-oil inlet), pitch angle and power setpoint only exist from 2018-06; the SCADA curtailment-loss columns are ~always 0 (use the status log / setpoint instead).
- Time split (reference / training / test start and end dates) lives in `.env` (`PENMANSHIEL_REFERENCE_START`, ...; checked in, no secrets) and is read by `penmanshiel.load_split()` into `pm.SPLIT`; `analysis_penmanshiel.ipynb` uses it, and `population_form_penmanshiel.ipynb` reads the resulting `period` column from `residuals.parquet`.
- `penmanshiel.py`: loading, status-log and SCADA flags, `healthy_mask`, time split helper, plain-English signal labels, `STOP_GROUPS` (stop classes by service-contract category; "Turbine fault" is the fault label used in the notebooks), `full_performance_mask` (10-minute rows wholly in IEC Full Performance, treating the status log's IEC category as a state), `fault_stop_confidence` (vote confidence Low/Medium/High per turbine-fault stop: −1 farm-wide, +1 service within 7 d, +1 comment). The population-form benchmark (test period by default; novelty cached for the whole record) uses turbine-fault stops at Medium+ confidence, excluding *Safety stop of WEC* and *Safety chain*.
- `utils.py`: small dataset-independent helpers (`daily_mean`, `normalise`: OLS of a signal on given inputs, daily mean of the residual).
- `detectors.py`: dataset-independent detectors (`PCAMonitor` with SPE/T², `persistence`, `cusum`, `page_hinkley`, `classify_change`).
- `eda_penmanshiel.ipynb` (static data, coverage, status/event logs) and `analysis_penmanshiel.ipynb` (healthy mask, normal-behaviour residuals, PCA, turbine grouping, peer-residual drift, injected-fault validation; ~4 min, writes `data/Penmanshiel/analysis/`).
- `population_form_penmanshiel.ipynb`: GP population-form explorer after Bull et al. 2021 (fixed, rolling 12-month and same-window leave-one-out forms, moving-window novelty). Reads `analysis/residuals.parquet` (residuals, flags, healthy, period), so run the analysis notebook first; starts in ~40 s. Its last section re-scores the saved benchmark novelty against the repair labels of `fault_logs_penmanshiel.ipynb` (`repair_episodes.parquet`; commented / likely / possible repairs), for the test period and the whole record; then novelty in the month before the fix against 60–90 days after it, and per-turbine novelty timelines with the repairs marked (`novelty_timeline(curve)`).
- `drift_penmanshiel.ipynb`: minimal pre-processing for drift: per signal, OLS of signal ~ power + rotor speed + ambient temperature on operating rows (P >= 10% rated), daily mean of measured − predicted (days with >= 18 rows). Then ruptures change points (settings in the `CPD` dict, `detect_changes(series, **overrides)`; mean-shift Pelt vs `KernelCPD` rbf) and an ipywidgets explorer overlaying the status log, filterable by status and IEC category. Last section: online detection with `changepoint-online` (FOCuS = CUSUM over all shift sizes, with restarts; NPFocus), thresholds calibrated on simulated AR(1) in-control years (~100 s).
- `cp_penmanshiel.ipynb`: power coefficient Cp = P / (½ ρ₀ A V_n³) with `density_adjusted_wind_speed` and ρ₀ = 1.225, on rows below rated power, in IEC Full Performance, with no Curtailment status, no SCADA curtailment loss, no Stop and P > 0; monthly median Cp per turbine against the farm with Theil–Sen trends, for all wind speeds and for 6–9 m/s only (`cp_over_time`); then FOCuS change points on daily Cp at 6–9 m/s minus the farm median, with major changes (|shift| ≥ 0.02 Cp) separated from the many tiny ones; then the population-form benchmark rebuilt on the same events and quiet months, scoring Cp FOCuS next to the saved *Power / wind speed* form novelty (`form_benchmark_samewin60.parquet`) (~35 s).
- `fault_logs_penmanshiel.ipynb`: which turbine-fault stops ended in a repair, without work orders. Episodes per turbine and component (keyword `COMPONENTS` on stop messages and comments), repair comments (Jan 2022 – Dec 2023 only) as labels, status-log score (non-campaign on-site visit, ≥ 24 h fault downtime, fault no longer recurring, −1 farm-wide) plus a SCADA step at the fix (relative to farm, calibrated on random dates). Per-turbine `timeline()` plot at each stage (~35 s). On-site visits for repairs are short (the work happens during the fault stop), so visit length isn't evidence.
- `detectors.py` also has `focus_thresholds` / `focus_with_restarts` (Gaussian FOCuS calibrated on simulated AR(1), with restarts), used by `cp_penmanshiel.ipynb`; `drift_penmanshiel.ipynb` still has its own in-notebook copy.
- Daily residual series are strongly autocorrelated: calibrate CUSUM/PH/SPE thresholds to a false-alarm rate on reference data rather than using textbook values.

`data/` and `.venv/` are git-ignored.
