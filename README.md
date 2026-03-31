# Macro Trading Dashboard

This is a Streamlit starter dashboard built for macro-aware trading.

## What it does

- Tracks core macro series through the official FRED API
- Shows a market pulse for key ETFs, VIX, oil, gold, BTC, and a dollar proxy
- Scores the environment across inflation, growth, labor, policy, and risk appetite
- Includes a Fed probabilities panel that tracks current odds and changes versus 1 day, 1 week, and 1 month ago
- Accepts an official CME FedWatch JSON source when you have access
- Falls back to a local sample CSV so you can test the interface immediately

## Files

- `app.py` - Streamlit app
- `data/fedwatch_sample.csv` - sample FedWatch-style data used if no CME source is provided
- `.env.example` - environment variable template
- `requirements.txt` - Python dependencies

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# paste your FRED key into .env
streamlit run app.py
```

## Keys and sources

### FRED
Create a FRED API key and place it in `FRED_API_KEY`. The app now auto-loads values from a local `.env` file if present.

### BEA
Optional for later extensions such as GDP, personal income, and table-based macro views.

### CME FedWatch
If you subscribe to the CME FedWatch API, place your JSON endpoint in `CME_FEDWATCH_JSON_URL` and your bearer token in `CME_FEDWATCH_BEARER_TOKEN`.

Because the public CME tool and the paid CME API do not expose the same public implementation details, the app accepts a direct JSON URL instead of hardcoding a private endpoint path.

## Expected FedWatch fields

The app can normalize the following common field names:

- `meeting_date` / `meetingDate`
- `target_range` / `targetRange`
- `prob_current` / `probabilityCurrent`
- `prob_1d` / `probability1d`
- `prob_1w` / `probability1w`
- `prob_1m` / `probability1m`
- `as_of` / `asOf`

## Good next upgrades

1. Replace delayed market tickers with your preferred real-time market data source.
2. Add an economic release calendar panel.
3. Add Discord-ready premarket summary output.
4. Add alerts when rate probabilities shift beyond a threshold.
5. Add sector mapping logic so the dashboard highlights what matters for SPY, QQQ, IWM, and sector ETFs.
