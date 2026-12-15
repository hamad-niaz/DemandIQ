# DemandIQ
### AI-Powered Demand Forecasting and Inventory Optimization

DemandIQ is an end-to-end machine learning application that forecasts product demand for the next 28 days and generates inventory replenishment recommendations using historical sales data, product prices, and machine learning.

## Key Features

- 28-day recursive demand forecasting using XGBoost.
- Historical sales and product price analysis.
- Automated safety stock calculation.
- Reorder point and reorder quantity recommendations.
- FastAPI backend for model inference.
- Interactive Streamlit dashboard with forecast visualization.
- Input validation and API error handling.

## System Architecture

| Component | Technology |
|---|---|
| Machine Learning | XGBoost Regressor |
| Backend | FastAPI |
| Frontend | Streamlit |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Model Persistence | XGBoost JSON, Joblib |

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
│   ├── feature_columns.pkl
│   └── inventory_config.pkl
├── data/
│   ├── product_history.csv
│   ├── calendar.csv
│   └── product_prices.csv
├── docs/
│   └── architecture.md
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/hamad-niaz/DemandIQ.git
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

**API Documentation:** `http://127.0.0.1:8000/docs`

**Dashboard:** `http://localhost:8501`

## Machine Learning Model

DemandIQ uses an XGBoost regression model trained on historical product sales, calendar features, lag features, rolling averages, and product prices.

The model generates recursive 28-day demand forecasts by using previous predictions to calculate subsequent forecast features.

## Inventory Optimization

The inventory optimization module calculates:

- Safety stock
- Reorder point
- Reorder quantity
- Stock status

Recommendations are based on predicted demand, current stock, lead time, and historical demand variability.

## Dataset

The project uses the **M5 Forecasting dataset** for historical sales, calendar, and product pricing information.

## Author

**Hamad Ullah Niaz**

Robotics and Artificial Intelligence | AI/ML Engineer
