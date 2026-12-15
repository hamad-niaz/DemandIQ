# DemandIQ
### AI-Powered Demand Forecasting and Inventory Optimization

DemandIQ is an end-to-end machine learning application that predicts product demand for the next 28 days and provides inventory replenishment recommendations.

## Key Features
- 28-day demand forecasting using XGBoost.
- Historical sales and product price analysis.
- Automated safety stock calculation.
- Reorder point and reorder quantity recommendations.
- FastAPI backend for model inference.
- Interactive Streamlit dashboard with forecast visualization.

## System Architecture

- **Machine Learning:** XGBoost Regressor
- **Backend:** FastAPI
- **Frontend:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Visualization:** Plotly

## Project Structure

```text
DemandIQ/
├── backend/
│   └── app/
│       └── main.py
├── frontend/
│   └── app.py
├── models/
│   ├── xgboost_model.json
│   └── feature_columns.pkl
├── data/
│   ├── product_history.csv
│   ├── calendar.csv
│   └── product_prices.csv
├── docs/
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd DemandIQ
```

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

Start the FastAPI backend:

```bash
uvicorn backend.app.main:app --reload
```

Start the Streamlit dashboard in a separate terminal:

```bash
streamlit run frontend/app.py
```

API documentation:

`http://127.0.0.1:8000/docs`

Dashboard:

`http://localhost:8501`

## Machine Learning Model

DemandIQ uses an XGBoost regression model trained on historical product sales, calendar information, lag features, rolling averages, and product prices.

The model generates recursive 28-day demand forecasts.

## Inventory Optimization

The inventory module calculates:
- Safety stock
- Reorder point
- Reorder quantity
- Stock status

Recommendations use predicted demand, current stock, lead time, and historical demand variability.

## Dataset

The project uses data from the **M5 Forecasting dataset**.

## Author

Hamad Ullah Niaz

Robotics and Artificial Intelligence | AI/ML Engineer