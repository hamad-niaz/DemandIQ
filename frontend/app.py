
import streamlit as st
import requests
import pandas as pd
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="DemandIQ",
    page_icon="📊",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/recommend"

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("📊 DemandIQ")
st.subheader("AI-Powered Demand Forecasting & Inventory Optimization")
st.caption("Powered by XGBoost | 28-Day Demand Forecasting")

st.divider()

# Sidebar inputs
st.sidebar.header("Inventory Configuration")

product_id = st.sidebar.text_input(
    "Product ID",
    value="HOBBIES_1_001_CA_1_validation"
)

current_stock = st.sidebar.number_input(
    "Current Stock",
    min_value=0,
    value=8,
    step=1
)

lead_time_days = st.sidebar.number_input(
    "Lead Time (Days)",
    min_value=1,
    value=7,
    step=1
)

generate = st.sidebar.button(
    "Generate Recommendation",
    type="primary",
    use_container_width=True
)

# Main dashboard
if generate:

    if not product_id.strip():
        st.error("Please enter a valid Product ID.")

    else:
        payload = {
            "product_id": product_id.strip(),
            "current_stock": int(current_stock),
            "lead_time_days": int(lead_time_days)
        }

        try:
            with st.spinner("Generating demand forecast..."):

                response = requests.post(
                    API_URL,
                    json=payload,
                    timeout=60
                )

            if response.status_code == 200:

                result = response.json()

                forecast = result["forecast"]
                inventory = result["inventory_recommendation"]

                st.success("Forecast generated successfully!")

                # Key metrics
                st.subheader("Inventory Overview")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "28-Day Forecast",
                    forecast["forecast_28_days"]
                )

                col2.metric(
                    "Current Stock",
                    inventory["current_stock"]
                )

                col3.metric(
                    "Safety Stock",
                    inventory["safety_stock"]
                )

                col4.metric(
                    "Reorder Quantity",
                    inventory["reorder_quantity"]
                )

                st.divider()

                # Daily forecast chart
                st.subheader("28-Day Demand Forecast")

                forecast_df = pd.DataFrame(
                    forecast["daily_forecasts"]
                )

                fig = px.line(
                    forecast_df,
                    x="date",
                    y="predicted_demand",
                    markers=True,
                    title="Daily Predicted Demand"
                )

                fig.update_layout(
                    xaxis_title="Date",
                    yaxis_title="Predicted Demand",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # Inventory recommendation
                st.subheader("Inventory Recommendation")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Reorder Point",
                    inventory["reorder_point"]
                )

                col2.metric(
                    "Inventory Status",
                    inventory["status"]
                )

                if inventory["status"] == "Reorder Required":
                    st.warning(
                        f"Reorder {inventory['reorder_quantity']} units."
                    )
                else:
                    st.success(
                        "Current inventory is sufficient."
                    )

                # Forecast data
                with st.expander("View Daily Forecast Data"):
                    st.dataframe(
                        forecast_df,
                        use_container_width=True
                    )

            else:
                st.error(
                    f"API Error {response.status_code}: "
                    f"{response.text}"
                )

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to DemandIQ API. "
                "Please start the FastAPI backend first."
            )

        except requests.exceptions.Timeout:
            st.error("Request timed out. Please try again.")

        except Exception as error:
            st.error(f"Unexpected error: {error}")

else:
    st.info(
        "Enter your product details in the sidebar "
        "and click Generate Recommendation."
    )
