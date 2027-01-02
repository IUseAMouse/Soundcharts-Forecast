## CHANGELOG - Tracks versions of the application and every change made

## Unreleased
### Added
- `run.command`: one-click launcher for macOS (Apple Silicon), the equivalent of `run.bat`
### Changed
- PyTorch 2.11 on macOS, the last release built for macOS 13 and older (2.13 on Windows)

## 0.3.0 - 30/12/2026
### Added
- `run.bat`: one-click launcher for Windows, which installs everything it needs on the first run
- Choice of the model: Chronos-3 (Small, Base), ci-proto, TimeSSM-2, t0-gamma, Timestral-209M
- Covariates: Soundcharts metrics (past), calendar of releases, concerts and promos (past and future), CSV (past and future)
- Whole available history as context, and a view of what the model actually read
- Backtest comparing context lengths and covariates on past periods
- New sources: TikTok, YouTube, playlists, Spotify popularity, Soundcharts score
- Test suite; `models` and `live` markers for the real weights and the real API

### Changed
- API calls are spent only on demand: cached artists open for free, the cost of an update is announced, and the search waits for Enter
- Chronos-2 replaced by Chronos-3
- The interval is now the 80% one (q10-q90), native to every model. The bootstrap that widened the quantiles is gone
- Spotify listeners and followers come from their own endpoints, which go further back than `retention`
- The server listens on this machine only (set `HOST` to change it)

### Fixed
- Every page answered 500 with Starlette 1.x
- The forecast could not run: `chronos-forecasting` was not a dependency
- A forecast froze the whole application while it ran
- Only the first 100 points of each request were read
- Asking for a longer period than the cached one returned the cached one
- Errors and expired sessions were silent: the button seemed to do nothing
- Parallel writes dropped artists from the cache index
- Refused credentials deleted the `.env` file
- The API key was readable in the session cookie
- `src/data/` was ignored by git, so a clone could not start

## 1.0.0 - 13/01/2026
### Added
- Initial commit of the soundcharts forecasting app
