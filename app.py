import streamlit as st
import pandas as pd
# import joblib

import warnings
warnings.filterwarnings("ignore")

model = joblib.load("RandomForest_model.pkl")
model_columns = joblib.load("model_columns.pkl")
model_options = joblib.load("model_options.pkl")

st.set_page_config(page_title ="Insurance Claim Predication" , page_icon="🚗",layout="centered")

st.title("Insurance Claim Predication")
st.write("This app predicts the car insurance premium based on the car model, year of manufacture, and mileage.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    subscription_length = st.slider("Subscription Length (in years)",0.0 , 14.0 , 5.7 , step =0.1)
    vehicle_age = st.slider("Vehicle Age (in years)",0.0 , 20.0 , 1.2, step =0.1)
    customer_age = st.slider("Customer Age (in years)", 35 ,75 ,44)
    region_density = st.number_input("Region Population Density(in people per square km)" , min_value = 0 , max_value = 80000 , value = 8794 , step =1)

with col2:
    vehicle_model = st.selectbox("Vehicle Model", model_options)
    is_parking_sensors = st.checkbox("Has Parking Sensors", value=True)
    is_front_fog_lights = st.checkbox("Has Front Fog Lights", value=True)
    is_brake_assist = st.checkbox("Has Brake Assist", value=True)
    is_power_steering = st.checkbox("Has Power Steering", value=True)
    is_driver_seat_height_adjustable = st.checkbox("Driver Seat Height Adjustable", value=True)
    is_day_night_rear_view_mirror = st.checkbox("Has Day/Night Rear View Mirror", value=True)
    is_speed_alert = st.checkbox("Has Speed Alert", value=True)

st.divider()

if st.button("Predict Insurance Premium",type="primary"):
    input_dict = {
        "subscription_length": subscription_length,
        "vehicle_age": vehicle_age,
        "customer_age": customer_age,
        "region_density": region_density,
        "vehicle_model": vehicle_model,
        "is_parking_sensors": int(is_parking_sensors),
        "is_front_fog_lights": int(is_front_fog_lights),
        "is_brake_assist": int(is_brake_assist),
        "is_power_steering": int(is_power_steering),
        "is_driver_seat_height_adjustable": int(is_driver_seat_height_adjustable),
        "is_day_night_rear_view_mirror": int(is_day_night_rear_view_mirror),
        "is_speed_alert": int(is_speed_alert),
    }

    input_df = pd.DataFrame([input_dict])
    #one hot encoding the vehicle model

    for col in model_columns:
        if col.startswith("model_"):
            input_df[col] = 1 if col == f"model_{vehicle_model}" else 0
    input_df = input_df.reindex(columns=model_columns , fill_value=0)
    proba = model.predict_proba(input_df)[0][1]
    predication = model.predict(input_df)[0]


    st.subheader("Predication Result")
    st.metric("Estimated CLaim Approved Probability",f"{proba * 100:.1f}%")

    if predication == 1:
      st.success("Approved")
    else:
        st.error("Rejeceted")

