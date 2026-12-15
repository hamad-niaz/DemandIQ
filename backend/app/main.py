
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import joblib
import xgboost as xgb
import pandas as pd
import math
import numpy as np

app = FastAPI(
    title="DemandIQ API",
    description="AI-powered Demand Forecasting and Inventory Optimization",
    version="1.0.0"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# Load trained model and features
model = xgb.XGBRegressor()
model.load_model(str(MODEL_DIR / "xgboost_model.json"))

feature_columns = joblib.load(
    MODEL_DIR / "feature_columns.pkl"
)

# Load historical product sales
HISTORY_PATH = DATA_DIR / "product_history.csv"

history_data = pd.read_csv(HISTORY_PATH)

print("Historical Data Loaded:", history_data.shape)


# Load calendar data
CALENDAR_PATH = DATA_DIR / "calendar.csv"

calendar_data = pd.read_csv(CALENDAR_PATH)

calendar_data["date"] = pd.to_datetime(calendar_data["date"])

# Map M5 day labels to actual dates
date_mapping = dict(
    zip(calendar_data["d"], calendar_data["date"])
)

history_data["date"] = history_data["day"].map(date_mapping)

print("Calendar Data Loaded:", calendar_data.shape)
print("Historical Data Loaded:", history_data.shape)
print("Missing Dates:", history_data["date"].isna().sum())


# Load product prices
PRICES_PATH = DATA_DIR / "product_prices.csv"

prices_data = pd.read_csv(PRICES_PATH)

print("Product Prices Loaded:", prices_data.shape)


# Input data validation
class DemandInput(BaseModel):
    day_of_week: int
    day_of_month: int
    week_of_year: int
    month: int
    year: int
    quarter: int
    lag_1: float
    lag_7: float
    lag_28: float
    rolling_mean_7: float
    rolling_mean_28: float
    sell_price: float | None = None
    price_available: int


class InventoryInput(BaseModel):
    forecast_28_days: float
    current_stock: int
    lead_time_days: int = 7
    daily_demand_std: float


@app.get("/")
def home():
    return {
        "message": "Welcome to DemandIQ API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "loaded",
        "historical_data": "loaded",
        "calendar_data": "loaded",
        "prices_data": "loaded"
    }


# Demand Forecasting
@app.post("/predict")
def predict_demand(data: DemandInput):

    input_df = pd.DataFrame(
        [data.model_dump()],
        columns=feature_columns
    )

    prediction = model.predict(input_df)[0]

    return {
        "predicted_demand": round(max(0, float(prediction)), 2)
    }


# Recursive 28-Day Demand Forecasting
def generate_28_day_forecast(product_id):

    # Get product historical sales
    product_history = history_data[
        history_data["id"] == product_id
    ].sort_values("date")

    if len(product_history) < 28:
        raise HTTPException(
            status_code=404,
            detail="Product not found or insufficient historical data"
        )

    # Extract historical sales
    sales_history = (
        product_history["sales"].astype(float).tolist()
    )

    last_date = product_history["date"].max()

    # Extract item and store IDs
    parts = product_id.split("_")

    item_id = "_".join(parts[:3])
    store_id = "_".join(parts[3:5])

    # Get next 28 calendar days
    future_calendar = calendar_data[
        calendar_data["date"] > last_date
    ].sort_values("date").head(28)

    if len(future_calendar) < 28:
        raise HTTPException(
            status_code=400,
            detail="Insufficient future calendar dates"
        )

    # Get product prices
    product_price_data = prices_data[
        (prices_data["item_id"] == item_id) &
        (prices_data["store_id"] == store_id)
    ]

    daily_forecasts = []

    # Recursive forecasting
    for _, calendar_row in future_calendar.iterrows():

        forecast_date = calendar_row["date"]

        # Retrieve weekly product price
        matching_price = product_price_data[
            product_price_data["wm_yr_wk"] ==
            calendar_row["wm_yr_wk"]
        ]

        if not matching_price.empty:
            sell_price = float(
                matching_price.iloc[0]["sell_price"]
            )
            price_available = 1
        else:
            sell_price = np.nan
            price_available = 0

        # Generate model features
        input_data = {
            "day_of_week": int(forecast_date.dayofweek),
            "day_of_month": int(forecast_date.day),
            "week_of_year": int(forecast_date.isocalendar().week),
            "month": int(forecast_date.month),
            "year": int(forecast_date.year),
            "quarter": int(forecast_date.quarter),
            "lag_1": sales_history[-1],
            "lag_7": sales_history[-7],
            "lag_28": sales_history[-28],
            "rolling_mean_7": float(
                np.mean(sales_history[-7:])
            ),
            "rolling_mean_28": float(
                np.mean(sales_history[-28:])
            ),
            "sell_price": sell_price,
            "price_available": price_available
        }

        input_df = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        # Predict next day demand
        prediction = model.predict(input_df)[0]

        prediction = max(0, float(prediction))

        # Add prediction to history
        sales_history.append(prediction)

        daily_forecasts.append({
            "date": forecast_date.strftime("%Y-%m-%d"),
            "predicted_demand": round(prediction, 2)
        })

    # Calculate total forecast
    total_forecast = sum(
        item["predicted_demand"]
        for item in daily_forecasts
    )

    return {
        "product_id": product_id,
        "forecast_days": 28,
        "forecast_28_days": round(total_forecast, 2),
        "daily_forecasts": daily_forecasts
    }


# Forecast API Endpoint
@app.get("/forecast/{product_id}")
def forecast_product_demand(product_id: str):

    return generate_28_day_forecast(product_id)


# Inventory Optimization
def optimize_inventory(
    forecast_demand,
    current_stock,
    lead_time_days,
    daily_demand_std
):
    z_score = 1.65

    daily_demand = forecast_demand / 28
    lead_time_demand = daily_demand * lead_time_days

    safety_stock = math.ceil(
        z_score * daily_demand_std * np.sqrt(lead_time_days)
    )

    reorder_point = lead_time_demand + safety_stock

    reorder_quantity = max(
        0,
        math.ceil(reorder_point - current_stock)
    )

    return {
        "forecast_28_days": round(forecast_demand, 2),
        "current_stock": current_stock,
        "safety_stock": safety_stock,
        "reorder_point": round(reorder_point, 2),
        "reorder_quantity": reorder_quantity,
        "status": (
            "Reorder Required"
            if current_stock <= reorder_point
            else "Stock Sufficient"
        )
    }


@app.post("/inventory/recommend")
def inventory_recommendation(data: InventoryInput):

    return optimize_inventory(
        forecast_demand=data.forecast_28_days,
        current_stock=data.current_stock,
        lead_time_days=data.lead_time_days,
        daily_demand_std=data.daily_demand_std
    )


# Combined Forecasting + Inventory Recommendation


from pydantic import BaseModel, Field

class ProductRecommendationInput(BaseModel):
    product_id: str = Field(min_length=1)
    current_stock: int = Field(ge=0)
    lead_time_days: int = Field(default=7, gt=0)



@app.post("/recommend")
def complete_recommendation(data: ProductRecommendationInput):

    # Generate 28-day demand forecast
    forecast_result = generate_28_day_forecast(
        data.product_id
    )

    forecast_demand = forecast_result["forecast_28_days"]

    # Calculate daily demand variability
    product_history = history_data[
        history_data["id"] == data.product_id
    ].sort_values("date")

    daily_demand_std = float(
        product_history["sales"].astype(float).std()
    )

    if not np.isfinite(daily_demand_std):
        daily_demand_std = 0.0

    # Optimize inventory
    inventory_result = optimize_inventory(
        forecast_demand=forecast_demand,
        current_stock=data.current_stock,
        lead_time_days=data.lead_time_days,
        daily_demand_std=daily_demand_std
    )

    return {
        "product_id": data.product_id,
        "forecast": forecast_result,
        "inventory_recommendation": inventory_result
    }
