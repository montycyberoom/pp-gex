# pp-gex

Automatic NDX gamma exposure (GEX) levels for the **PP GEX Auto** TradingView indicator.

## How it works

1. **GitHub Actions** runs `pp_gex.py --auto` (NDX + QQQ combined, All and 0DTE sets) at 8:45 AM and 12:30 PM ET (Mon–Fri) and 6:15 PM ET (Sun–Thu).
2. The script writes `levels.json`, renders `PP_GEX_Zones.pine` from `PP_GEX_Zones.template.pine`, and posts to Discord if the `DISCORD_WEBHOOK` secret is set.
3. A Claude scheduled task reads `PP_GEX_Zones.pine` a few minutes later and saves it as the next version of the **PP GEX Auto** script on TradingView.

## Run by hand

```
pip install yfinance pandas numpy
python pp_gex.py "^NDX" 7          # print levels only
python pp_gex.py "^NDX" 7 --auto   # also write levels.json + PP_GEX_Zones.pine
```

## Discord (optional)

Repo → Settings → Secrets and variables → Actions → New repository secret → name `DISCORD_WEBHOOK`, value = your channel's webhook URL.

## Daylight saving time

The schedule in `.github/workflows/gex.yml` is in UTC. When clocks spring forward in March, change `45 13` to `45 12`, `30 17` to `30 16`, and `15 23` to `15 22`.

## Data

Uses free Yahoo Finance data. Fine for personal use; switch to a licensed options data feed before selling levels.
