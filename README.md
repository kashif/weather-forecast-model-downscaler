# weather-forecast-model-downscaler

The experimental hourly **France precipitation downscaler** is described below under
[Hourly precipitation](#hourly-precipitation). Temperature workflows remain as documented here.

Train a downscaler that turns a 0.25° ensemble temperature forecast into 5.5 km maps over France, and
apply it to AIFS Ensemble 1.0 forecasts read from Earthmover.

The downscaler is a small U-Net trained on pairs of ERA5 (coarse) and CERRA (fine). It learns the
correction from the interpolated coarse field to the fine one, from the terrain, the coast, the time of
day and of year, and a draw of noise, so every coarse member yields several plausible fine maps.
Running the forecast models themselves lives in a separate project,
[earth2studio-pipeline](https://github.com/EmmaScharfmann/earth2studio-pipeline).

## Setup

```bash
uv sync
uv run arraylake auth login      # Earthmover account: ERA5 and AIFS-ENS
uv run hf auth login             # model and datasets on the Hugging Face Hub
```

AIFS-ENS comes from the [Earthmover marketplace](https://app.earthmover.io/marketplace/6a10729e8a69e6bcaeae0f90).
Subscribing creates a repository under your organisation; set `forecasts.source` in `config_spatial.yaml` to it.

## Tutorial

`tutorial_inference.ipynb` fetches an AIFS-ENS run, applies the published downscaler
([EmmaScharfmann/france-temperature-downscaler](https://huggingface.co/EmmaScharfmann/france-temperature-downscaler)),
maps both forecasts, and evaluates them against CERRA, CERRA's own floor and Météo-France stations.

`training_tutorial.ipynb` trains the downscaler from scratch: it pairs ERA5 from Earthmover with CERRA
from the Hub, trains on 2014 to 2019, scores the model on 2020 against interpolation, and saves a
checkpoint that `tutorial_inference.ipynb` can load.

`tutorial_temporal.ipynb` fills the hours between AIFS-ENS's 6-hourly steps with the hourly model
([kashif/france-temperature-hourly-downscaler](https://huggingface.co/kashif/france-temperature-hourly-downscaler)),
reading the forecast from ECMWF's open data, and scores it hour by hour against the stations.

## Configuration

`config_spatial.yaml` configures the spatial downscaler and everything shared (region, paths, stations,
evaluation). `config_temporal.yaml` starts with `extends: config_spatial.yaml` and lists only what the
hourly model changes, plus its own `temporal` section, so the two files show what is common and what is
specific. Every script takes `--config`; command-line flags override it.

## Pipeline

| Step | Script |
|---|---|
| Download the CERRA target (Copernicus account) | `scripts/download_cerra.py` |
| Pair it with ERA5 from Earthmover | `scripts/build_pairs.py`, then `--consolidate` |
| Train | `scripts/train_downscaler.py --out runs/crps` |
| Check the model against its target's floor | `scripts/check_target_floor.py --model runs/crps/model.pt --start ... --end ...` |
| Check the power spectrum | `scripts/check_spectrum.py --model runs/crps/model.pt` |
| Fetch AIFS-ENS forecasts | `scripts/fetch_forecasts.py --start 2025-08-01 --end 2025-08-31` |
| Downscale them | `scripts/downscale_forecasts.py --model runs/crps/model.pt` |
| Score both against stations | `scripts/eval_downscaled.py` |
| Publish the model or datasets to the Hub | `scripts/publish.py` |

For hourly output between the 6-hourly steps, every script takes `--config config_temporal.yaml`:

| Step | Script |
|---|---|
| Download hourly CERRA (analyses plus their +1 h/+2 h forecasts) | `scripts/download_cerra.py` |
| Pair it with ERA5, from Google's public copy | `scripts/build_pairs.py` |
| Train, starting from the spatial model | `scripts/train_downscaler.py --temporal --out runs/hourly` |
| Fine-tune it with CRPS on block averages too, against grain from the noise | `scripts/train_downscaler.py --temporal --init-hourly runs/hourly/model.pt --multiscale 2 4 8 16 --epochs 6 --learning-rate 3e-4 --out runs/hourly_ms` |
| Fetch AIFS-ENS from ECMWF open data, no account needed | `scripts/fetch_forecasts.py --start ... --end ...` |
| Downscale every hour, with the spatial model as baseline | `scripts/downscale_hourly.py --hourly runs/hourly_ms/model.pt --spatial runs/spatial/model.pt` |
| Score each against stations | `scripts/eval_downscaled.py --forecasts outputs/hourly/forecasts/*.zarr --downscaled outputs/hourly/hourly/*.zarr` |
| Animate one forecast hour by hour, next to the stations | `scripts/movie_hourly.py --run outputs/hourly --stations` |
| Power spectra in space and time against CERRA | `scripts/check_spectrum.py --model runs/spatial/model.pt --hourly runs/hourly_ms/model.pt` |

The hourly pairs must be on the same grid as the spatial model, which `target.crop_like` takes care of for the
published one; training refuses them otherwise. `scripts/movie_hourly.py --forecast ... --downscaled ...`
animates the spatial model alone, at the forecast's own steps. `fetch_forecasts.py --source open-data:ifs-ens`
reads IFS ENS (or `ifs`, `aifs-single`) from the same open data.

## Layout

- `downscale/`: the library. `sources.py` (ERA5 and AIFS-ENS access), `open_data.py` (ECMWF open data),
  `downscaler.py` (network and checkpoint), `hourly.py` (the hourly model), `inference.py` (apply to a forecast), `evaluation.py` and `plots.py` (scores and figures
  for the tutorial), `stations.py` and `station_scoring.py` (observations and scoring), `diagnostics.py`
  (report figures), `fetch.py` and `publish.py` (Hub datasets).
- `scripts/`: the pipeline steps above.
- `tests/`: `uv run pytest`, on synthetic data, no network needed.
- `findings.md`: behaviour of the data and libraries worth knowing.

## Hourly precipitation over France

The supported rainfall recipe is the joint terrain-conditioned downscaler in
`config_precipitation_year.yaml`. It generates hourly precipitation ensembles
on a 0.1° grid using six-hour atmospheric and rainfall forcing. The model
predicts overlapping twelve-hour sequences and uses static terrain and
temporally coherent noise.

The reference checkpoint was trained on all 8,760 hours of 2019 using ERA5
forcing and hourly PARDIG targets. It used the 15th of each month in 2020 for
validation. Its four seasonal 2022 case studies measure agreement with PARDIG.
The reference run initialized from an earlier terrain checkpoint. Supply those
weights with `--init-checkpoint` to reproduce that initialization. The default
recipe trains from scratch, so its selected weights can differ.

With a CERRA `static.zarr` already available, build the covariates on the
rainfall grid from a small sample pack. Substitute the path to your CERRA
static store in the second command.

```sh
uv run python scripts/precipitation.py fetch \
  --start 2019-01-01T01:00 --end 2019-01-01T06:00 \
  --out data/precipitation/grid_sample.zarr
uv run python scripts/precipitation.py terrain \
  --grid data/precipitation/grid_sample.zarr --cerra data/cerra_hourly/static.zarr \
  --out data/precipitation/terrain.zarr
uv run python scripts/precipitation_year.py
```

The runner caches hourly targets and forcing, saves resumable training state,
and evaluates the selected checkpoint on held-out PARDIG dates. The annual
trainer loads the prepared pack into memory. Training features alone occupy
about 17 GB.

To apply the checkpoint to a single operational AIFS forecast and make a
movie, run:

```sh
uv run python scripts/precipitation_live.py \
  --init 2026-11-15T06:00 --hours 96 --members 32 \
  --out outputs/precipitation_live/20261115T0600
```

The samples share one global forecast and show the downscaler's conditional
uncertainty. The release evidence should report ERA5/PARDIG agreement, gauge
detection, and operational forcing separately. For a comparison aligned with
Precipitating Evals, score the raw and downscaled forecasts on identical
initializations, six-hour windows, grid cells and reference masks. Assess
hourly detection separately using the same gauges and valid hours for both
methods.

On the 96 held-out PARDIG hours, the reference checkpoint's ensemble CRPS
was 0.0173 mm versus 0.0335 mm for the coarse ERA5 interval mean. Hourly RMSE
was 0.172 versus 0.174 mm. These compare ERA5-driven estimates with the
training reference on four dates and provide limited evidence for heavy-rain
detection.

One archived AIFS Single run initialized at 06 UTC on 15 November 2026 provides
an initial operational comparison. Over its first 24 forecast hours, both
forecasts were scored on the same Météo-France gauge reports. Summing the fine
members to six-hour totals and conservatively averaging them to the native
AIFS grid gives an RMSE of 2.56 mm, versus 2.14 mm for raw AIFS. At hourly
resolution, the downscaler reduces MAE from 0.390 to 0.342 mm versus an even
split of raw AIFS totals, while RMSE rises from 0.821 to 0.832 mm. The
ensemble mean and raw hourly baseline both miss all 23 gauge hours above
10 mm. This is one cycle from AIFS Single. The blog compares AIFS ENS across
many initializations. [Pilot scores](examples/france_precipitation/operational_gauge_pilot.json)

### Verify against gauges and radar

The observation evaluator ported from PR #8 compares the downscaler, PARDIG,
and two coarse forcing baselines with Météo-France hourly gauges and EURADCLIM
v3 gauge-adjusted radar. Radar and PARDIG scores use the same observed grid
cells and hours. Gauges use station locations and quality flags 0 and 1.
The report includes intensity distributions, CRPS, threshold scores and
neighbourhood skill where a gridded reference supports it.

```sh
uv run python scripts/precipitation_test_pack.py choose
uv run python scripts/precipitation_test_pack.py build
uv run python scripts/precipitation_obs_eval.py \
  --pairs data/precipitation/obs_test/test.zarr
```

The wet-day selector uses gauge observations to find cases with measurable
rain. Interpret those scores as a wet-weather stress test. The default 2022–23
dates overlap EURADCLIM v3 and are outside the annual model's training and
validation periods. Set `KNMI_API_KEY` for sustained radar downloads, or pass
`--no-radar` for a gauge and PARDIG run. Each evaluation saves a JSON report, a
Markdown summary, and diagnostics in `outputs/precipitation_obs_eval`.

A 144-step warm-start pilot tested the finer ensemble noise and removal of
ensemble-mean MSE proposed in PR #8. On four previously inspected 2025 cases
with ERA5 forcing, gauge CRPS was 0.0998 mm for the candidate, compared with
0.0945 mm for the matched fine-tuning control and 0.0939 mm for the annual
checkpoint. All three had zero gauge CSI at 10 mm/hour. This short run supports
keeping the annual recipe as the default. The
[pilot record](examples/france_precipitation/observation_finetune_pilot.json)
includes scores, training settings, and checkpoint fingerprints.

One complete epoch from random weights covered all 8,760 hours of 2019
in 1,459 overlapping training windows. On the same four 2025 cases, gauge
CRPS was 0.0928 mm, compared with 0.0939 mm for the existing annual
checkpoint. PARDIG CRPS was 0.0579 versus 0.0566 mm, and both models had zero
gauge CSI at 10 mm/hour. These dates use ERA5 forcing and had been inspected
in earlier experiments. See the [full-year scratch record](examples/france_precipitation/full_year_scratch.json)
for both checkpoints' scores and the settings used.

For a side-by-side rainfall movie, give `scripts/movie_precipitation.py`
the paired reference pack and both prediction packs for the same consecutive
hours. Use `--comparison-label` and `--prediction-label` to identify the two
checkpoints. The scratch comparison uses 15 April 2025, the day with the
largest domain-mean PARDIG accumulation among the four evaluated dates.
