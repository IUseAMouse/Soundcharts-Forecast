# 🎵 Soundcharts Forecast App

Forecasts the metrics of an artist (Spotify, Instagram, TikTok, YouTube) with confidence intervals, using the Soundcharts API and zero-shot time series foundation models.

## 🚀 Installation

### Windows, in one click

1. Download the project as a `.zip`, right-click it and choose "Extract all".
2. Double-click `run.bat`. The first launch installs everything (Python included) and takes several minutes; the next ones only start the app.

If Windows shows a blue "Windows protected your PC" window, click "More info", then "Run anyway". Keep the black window open while using the app, and close it to stop.

### macOS, in one click

Requires an Apple Silicon Mac (M1 or later): PyTorch no longer supports Intel Macs.

1. Download the project as a `.zip` and double-click it to extract it (Safari may already have done it).
2. Double-click `run.command`. The first launch installs everything (Python included) and takes several minutes; the next ones only start the app.

The first time, macOS refuses to open the file. Click "Done" (not "Move to Trash"), open System Settings > Privacy & Security (System Preferences > Security & Privacy before macOS 13), scroll down to "Security" and click "Open Anyway" next to `run.command`, then confirm with your password. The button stays for about an hour after the refusal. If macOS then asks whether Terminal may access the folder, click "Allow". Keep the Terminal window open while using the app, and close it to stop.

### With uv

Requires Python 3.11+ and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/IUseAMouse/Soundcharts-Forecast.git
cd Soundcharts-Forecast
uv sync
uv run python run.py
```

The application opens in your browser. A model is downloaded the first time it is used (39 MB to 1 GB).

On first launch, enter your Soundcharts **App ID** and **API Key**. They can be saved in a `.env` file at the root (`SOUNDCHARTS_APP_ID`, `SOUNDCHARTS_API_KEY`).

## 📊 How it works

1. **Search** an artist and **load** their data. The API returns 100 points per call, so the first full load of an artist takes several dozen calls of your quota; later updates take one call per source. Everything else (browsing cached artists, forecasts, backtests) is free.
2. **Complete the calendar** with the planned releases, concerts and promos. Past ones come from Soundcharts.
3. **Choose** the metric, the model, the context and the covariates, then forecast.
4. **Test on the past** to see whether more context or more covariates help for this artist. They do not always.

### Models

| Model | Author | Parameters | Max. context | License |
|---|---|---|---|---|
| Chronos-3 Small (default), Base | Amazon | 156M, 473M | 32,768 | Apache-2.0 |
| ci-proto | Continuous Intelligence | 167M | 16,384 as loaded here | ci-proto Licence: attribution and notification if the app is offered outside the company |
| TimeSSM-2 | Yvann Vincent | 9.6M | 32,768 | Apache-2.0 |
| t0-gamma | The Forecasting Company | 256M | not documented | Apache-2.0 |
| Timestral-209M | Mistral AI | 209M | 32,768 | Modified MIT: not above $20M of monthly revenue |

### Covariates

- **Known in advance**: the calendar, and the columns of a CSV that covers the history and the whole horizon.
- **Known in the past only**: the other Soundcharts metrics, and CSV columns that stop before the end of the horizon.

A kind of event that never happened in the history is ignored: the model has nothing to learn its effect from.

CSV format: a `date` column (`2027-01-31` or `31/01/2027`), then one numeric column per covariate, separated by `,` or `;`.

## 🧪 Tests

```bash
uv sync --extra dev
uv run pytest -n auto                    # fast, no network
uv run pytest -m models                  # the real models, several GB
COSHCO_LIVE=1 uv run pytest -m live      # the real API, spends quota
```

## 📁 Project Structure

```
├── run.py              # Entry point
├── src/
│   ├── main.py         # FastAPI application
│   ├── routes/         # Pages
│   ├── templates/, static/
│   ├── api/            # Soundcharts API client
│   ├── data/           # Sources, cache, events
│   └── forecast/       # models.py (registry), features.py (covariates), service.py (forecast, backtest)
├── tests/
└── data/               # Local cache (gitignored)
```

`src/app.py`, `src/ui/` and `src/forecast/ttm.py` belong to the former Streamlit version and are no longer used.

## ⚠️ Important Notes

- Never push the `.env` file or the `data/` folder
- The application runs on CPU; a GPU is used when there is one
