
# DemandIQ - System Architecture

## 1. Project Overview

DemandIQ is an AI-powered demand forecasting and inventory optimization system.

It uses an XGBoost regression model to predict product demand for the next 28 days and provides inventory replenishment recommendations.

## 2. System Architecture

The system consists of four main components:

### Frontend
- Built with Streamlit.
- Accepts Product ID, Current Stock and Lead Time.
- Displays demand forecasts and inventory recommendations.
- Visualizes daily demand using Plotly.

### Backend
- Built with FastAPI.
- Provides REST API endpoints.
- Handles forecasting and inventory optimization.
- Validates user inputs using Pydantic.

### Machine Learning Model
- Algorithm: XGBoost Regressor.
- Dataset: M5 Forecasting Dataset.
- Forecast Horizon: 28 Days.
- Features: 13 engineered features.
- Forecasting Strategy: Recursive Multi-Step Forecasting.

### Inventory Optimization
- Calculates daily demand variability.
- Calculates safety stock.
- Determines reorder point.
- Recommends reorder quantity.

## 3. Data Pipeline

1. Load historical sales data.
2. Process calendar information.
3. Merge product selling prices.
4. Perform feature engineering.
5. Train XGBoost model.
6. Save trained model and feature columns.
7. Load model into FastAPI.

## 4. API Workflow

1. User enters product information.
2. Streamlit sends a POST request to `/recommend`.
3. FastAPI generates a 28-day demand forecast.
4. Inventory optimizer calculates replenishment requirements.
5. API returns forecast and inventory recommendations.
6. Streamlit displays the results.

## 5. Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- FastAPI
- Pydantic
- Streamlit
- Plotly
- Joblib
- Git and GitHub
