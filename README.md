# Game day picks

Predicts the winners of upcoming NFL and NBA games from past results, rosters, player stats and injuries.
GitHub refreshes the picks six times a day and publishes them as a web page. The runs are scheduled for 5:17, 8:17 and
11:17 AM and 2:17, 5:17 and 8:17 PM Central, but GitHub can start them hours late.

## How accurate is it?
Tested on nine seasons, predicting each one from earlier seasons only:

| | Model | Always the home team | Betting favorites |
|---|---|---|---|
| NFL | 65.4% | 54.1% | 66.6% |
| NBA | 65.2% | 55.6% | not tested |

For information only. This is not betting advice.

## Everyday use
- **Refresh now:** Actions tab, "Refresh picks", "Run workflow".
- **Change the times:** edit the `cron` line in `.github/workflows/refresh.yml`.
- **Track record:** `output/history.csv` keeps the last pick made before each game and whether it was right.

## Run it on a Windows computer
1. Install Python from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
2. Download this repository (Code, Download ZIP), unzip it and double-click `run_predictor.bat`.

On a Mac or Linux: `pip install -r requirements.txt`, then `python predict.py`.

## Files
- `predict.py`: the main program. `nfl.py` and `nba.py` measure each league's games. `sources.py` downloads the data.
- `report.py`: the web page. `backtest.py`: tests the models on past seasons.

## Data
[nflverse](https://github.com/nflverse/nflverse-data) and
[SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data), both under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project is not affiliated with the NFL or NBA.
