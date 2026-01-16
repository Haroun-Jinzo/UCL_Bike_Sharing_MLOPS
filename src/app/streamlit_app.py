import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="🚴 Bike Rental Prediction",
    page_icon="🚴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API endpoints
API_V1_URL = "http://localhost:8000"
API_V2_URL = "http://localhost:8001"

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .prediction-value {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
    }
    .status-ok {
        color: #4CAF50;
        font-weight: bold;
    }
    .status-down {
        color: #f44336;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

def check_api_health(url, name):
    """Check if API is healthy"""
    try:
        response = requests.get(f"{url}/health", timeout=3)
        if response.status_code == 200:
            data = response.json()
            return True, data
        return False, None
    except:
        return False, None

def make_prediction(url, data):
    """Make prediction request to API"""
    try:
        response = requests.post(f"{url}/predict", json=data, timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        st.error(f"Error: {e}")
        return None

# Header
st.markdown('<h1 class="main-header">🚴 Bike Rental Prediction System</h1>', unsafe_allow_html=True)

# Sidebar - API Status
st.sidebar.header("📊 API Status")

v1_status, v1_info = check_api_health(API_V1_URL, "API v1")
v2_status, v2_info = check_api_health(API_V2_URL, "API v2")

col1, col2 = st.sidebar.columns(2)
with col1:
    if v1_status:
        st.success("✅ API v1")
        st.caption(f"Model: {v1_info.get('model_type', 'N/A')}")
    else:
        st.error("❌ API v1")

with col2:
    if v2_status:
        st.success("✅ API v2")
        st.caption(f"Model: {v2_info.get('model_type', 'N/A')}")
    else:
        st.error("❌ API v2")

st.sidebar.divider()

# API Selection
st.sidebar.header("🔧 Settings")
api_choice = st.sidebar.radio(
    "Select API Version",
    ["API v1 (Baseline)", "API v2 (Optuna Optimized)", "Compare Both"],
    index=0
)

# Main content - Input Features
st.header("📝 Input Features")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📅 Time Features")
    
    hour = st.slider("Hour of Day", 0, 23, 10, help="Hour (0-23)")
    month = st.selectbox("Month", list(range(1, 13)), index=0, 
                         format_func=lambda x: datetime(2024, x, 1).strftime('%B'))
    year = st.selectbox("Year", [0, 1], format_func=lambda x: "2011" if x == 0 else "2012")
    weekday = st.selectbox("Day of Week", list(range(7)), 
                           format_func=lambda x: ["Monday", "Tuesday", "Wednesday", 
                                                  "Thursday", "Friday", "Saturday", "Sunday"][x])

with col2:
    st.subheader("🌤️ Weather Features")
    
    weather_options = {
        1: "☀️ Clear/Partly Cloudy",
        2: "🌥️ Mist/Cloudy",
        3: "🌧️ Light Rain/Snow",
        4: "⛈️ Heavy Rain/Snow"
    }
    weathersit = st.selectbox("Weather Situation", [1, 2, 3, 4], 
                               format_func=lambda x: weather_options[x])
    
    temp = st.slider("Temperature (Normalized)", 0.0, 1.0, 0.24, 0.01,
                     help="Normalized temperature (0-1)")
    atemp = st.slider("Feeling Temperature (Normalized)", 0.0, 1.0, 0.29, 0.01,
                      help="Normalized feeling temperature (0-1)")
    hum = st.slider("Humidity (Normalized)", 0.0, 1.0, 0.81, 0.01,
                    help="Normalized humidity (0-1)")
    windspeed = st.slider("Wind Speed (Normalized)", 0.0, 1.0, 0.0, 0.01,
                          help="Normalized wind speed (0-1)")

with col3:
    st.subheader("📋 Day Type")
    
    season_options = {
        1: "🌸 Spring",
        2: "☀️ Summer",
        3: "🍂 Fall",
        4: "❄️ Winter"
    }
    season = st.selectbox("Season", [1, 2, 3, 4], 
                          format_func=lambda x: season_options[x])
    
    holiday = st.checkbox("🎉 Holiday", value=False)
    workingday = st.checkbox("💼 Working Day", value=False)

# Prepare input data
input_data = {
    "season": season,
    "yr": year,
    "holiday": 1 if holiday else 0,
    "weekday": weekday,
    "workingday": 1 if workingday else 0,
    "weathersit": weathersit,
    "temp": temp,
    "atemp": atemp,
    "hum": hum,
    "windspeed": windspeed,
    "hr": hour,
    "mnth": month
}

st.divider()

# Prediction Button
if st.button("🔮 Predict Bike Rentals", type="primary", use_container_width=True):
    st.header("📈 Prediction Results")
    
    if api_choice == "Compare Both":
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("API v1 (Baseline)")
            if v1_status:
                with st.spinner("Predicting..."):
                    result = make_prediction(API_V1_URL, input_data)
                if result:
                    st.metric(
                        label="Predicted Bike Rentals",
                        value=f"🚴 {result['prediction']:.0f}",
                    )
                    st.info(f"Model Version: {result.get('model_version', 'v1')}")
            else:
                st.error("API v1 is not available")
        
        with col2:
            st.subheader("API v2 (Optuna)")
            if v2_status:
                with st.spinner("Predicting..."):
                    result = make_prediction(API_V2_URL, input_data)
                if result:
                    st.metric(
                        label="Predicted Bike Rentals",
                        value=f"🚴 {result['prediction']:.0f}",
                    )
                    st.info(f"Model Version: {result.get('model_version', 'v2')}")
            else:
                st.error("API v2 is not available")
    
    else:
        # Single API prediction
        api_url = API_V1_URL if "v1" in api_choice else API_V2_URL
        api_status = v1_status if "v1" in api_choice else v2_status
        
        if api_status:
            with st.spinner("Making prediction..."):
                result = make_prediction(api_url, input_data)
            
            if result:
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.markdown("""
                    <div class="prediction-box">
                        <h3>Predicted Bike Rentals</h3>
                        <p class="prediction-value">🚴 {:.0f}</p>
                        <p>bikes expected</p>
                    </div>
                    """.format(result['prediction']), unsafe_allow_html=True)
                    
                st.success(f"✅ Prediction successful using {api_choice}")
                
                # Show additional info
                with st.expander("📋 Prediction Details"):
                    st.json({
                        "prediction": result['prediction'],
                        "model_version": result.get('model_version', 'N/A'),
                        "input_features": input_data
                    })
        else:
            st.error(f"❌ Selected API is not available. Please start the API first.")

# Feature importance visualization
st.divider()
st.header("📊 Feature Overview")

# Create a summary of current input
feature_df = pd.DataFrame({
    'Feature': ['Hour', 'Temperature', 'Humidity', 'Wind Speed', 'Season', 'Weather'],
    'Value': [hour, temp, hum, windspeed, season, weathersit],
    'Normalized': [hour/23, temp, hum, windspeed, season/4, weathersit/4]
})

fig = px.bar(
    feature_df, 
    x='Feature', 
    y='Normalized',
    color='Normalized',
    color_continuous_scale='Blues',
    title='Current Feature Values (Normalized)'
)
fig.update_layout(showlegend=False)
st.plotly_chart(fig, use_container_width=True)

# Hourly prediction simulation
st.subheader("📈 Hourly Prediction Trend")

if st.button("🔄 Generate Hourly Predictions", use_container_width=True):
    api_url = API_V1_URL if v1_status else API_V2_URL
    api_available = v1_status or v2_status
    
    if api_available:
        predictions = []
        progress = st.progress(0)
        
        for h in range(24):
            hourly_data = input_data.copy()
            hourly_data['hr'] = h
            result = make_prediction(api_url, hourly_data)
            if result:
                predictions.append({'Hour': h, 'Predicted Rentals': result['prediction']})
            progress.progress((h + 1) / 24)
        
        if predictions:
            pred_df = pd.DataFrame(predictions)
            fig = px.line(
                pred_df, 
                x='Hour', 
                y='Predicted Rentals',
                markers=True,
                title='Predicted Bike Rentals Throughout the Day'
            )
            fig.update_traces(line_color='#1E88E5', marker_color='#1E88E5')
            st.plotly_chart(fig, use_container_width=True)
            
            # Show peak hours
            peak_hour = pred_df.loc[pred_df['Predicted Rentals'].idxmax()]
            st.info(f"🔝 Peak hour: {int(peak_hour['Hour'])}:00 with {peak_hour['Predicted Rentals']:.0f} predicted rentals")
    else:
        st.error("No API available. Please start at least one API.")

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: gray;">
    <p>🚴 Bike Rental Prediction System | MLOps Project</p>
    <p>Built with Streamlit, FastAPI, PyTorch & MLflow</p>
</div>
""", unsafe_allow_html=True)
