# AI Business Analytics Assistant (Task 5 - Week 5)

Upload a CSV or Excel file and get cleaning, an interactive dashboard, trend analysis,
sales prediction, AI-style insights, plain-English Q&A and a PDF report.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501, upload `sample_sales_data.csv` (or click **Load sample dataset**).

## Feature map

| Task requirement        | Where                                              |
|-------------------------|----------------------------------------------------|
| CSV / Excel upload      | Sidebar uploader (multi-sheet Excel supported)     |
| Data cleaning           | `clean_data()` - report in the *Data & Cleaning* tab |
| Automated charts        | *Dashboard* tab (trend, share, top-N, histogram, correlation, seasonality) |
| Trend analysis          | *Trends* tab (direction, R², growth, anomalies)    |
| Sales prediction        | *Forecast* tab (4 models, back-tested, best auto-selected) |
| AI-generated insights   | *AI Insights* tab (+ optional Gemini narrative)    |
| Natural language query  | *Ask Your Data* tab (works offline)                |
| Interactive dashboard   | Global filters + interactive Plotly charts         |
| PDF report generation   | *Report* tab                                       |

## Optional Gemini

Set `GEMINI_API_KEY` in your environment (or paste it in the sidebar) to enable the AI executive
summary and Gemini commentary on answers. Everything else works without a key.

## Example questions

- total revenue
- top 5 products by revenue
- monthly sales in 2024
- which region has the lowest profit
- average discount by category
- forecast next 3 months
- correlation between quantity and revenue
