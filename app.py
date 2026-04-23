import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os

# -------------------------------
# TITLE
# -------------------------------
st.title("Inventory Demand Forecasting App")
st.write("Predict realistic sales values")

# -------------------------------
# LOAD MODEL
# -------------------------------
try:
    model = pickle.load(open('model.pkl', 'rb'))
    poly = pickle.load(open('poly.pkl', 'rb'))
    st.success("Model loaded successfully ✅")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# -------------------------------
# LOAD DATASET
# -------------------------------
try:
    file_path = os.path.join(os.getcwd(), "Train.csv")
    df = pd.read_csv(file_path)
    st.success("Dataset loaded successfully ✅")
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# -------------------------------
# USER INPUTS (REALISTIC DEFAULTS)
# -------------------------------
item_id = st.text_input("Item Identifier (e.g., FDX07)")

item_weight = st.number_input("Item Weight", min_value=1.0, max_value=30.0, value=10.0)
item_visibility = st.number_input("Item Visibility", min_value=0.01, max_value=0.5, value=0.05)
item_mrp = st.number_input("Item MRP", min_value=10.0, max_value=500.0, value=150.0)
outlet_year = st.number_input("Outlet Establishment Year", min_value=1985, max_value=2025, value=2005)

item_fat = st.selectbox("Item Fat Content", ["Low Fat", "Regular"])

item_type = st.selectbox(
    "Item Type",
    ["Dairy", "Soft Drinks", "Meat", "Fruits and Vegetables", "Snack Foods"]
)

outlet_size = st.selectbox("Outlet Size", ["Small", "Medium", "High"])

location = st.selectbox("Outlet Location Type", ["Tier 1", "Tier 2", "Tier 3"])

outlet_type = st.selectbox(
    "Outlet Type",
    ["Grocery Store", "Supermarket Type1", "Supermarket Type2", "Supermarket Type3"]
)

# -------------------------------
# PREDICTION
# -------------------------------
if st.button("Predict Sales"):
    try:
        # -------------------------------
        # VISIBILITY RATIO (SAFE)
        # -------------------------------
        item_data = df[df['Item_Identifier'] == item_id]

        if len(item_data) == 0:
            visibility_ratio = item_visibility
        else:
            avg_visibility = item_data['Item_Visibility'].mean()

            if avg_visibility == 0 or pd.isna(avg_visibility):
                visibility_ratio = item_visibility
            else:
                visibility_ratio = item_visibility / avg_visibility

        # 🔥 Prevent extreme values
        visibility_ratio = min(visibility_ratio, 5)

        # -------------------------------
        # MANUAL ENCODING
        # -------------------------------
        fat_map = {"Low Fat": 0, "Regular": 1}

        item_type_map = {
            "Dairy": 0,
            "Soft Drinks": 1,
            "Meat": 2,
            "Fruits and Vegetables": 3,
            "Snack Foods": 4
        }

        size_map = {"Small": 0, "Medium": 1, "High": 2}

        location_map = {"Tier 1": 0, "Tier 2": 1, "Tier 3": 2}

        outlet_map = {
            "Grocery Store": 0,
            "Supermarket Type1": 1,
            "Supermarket Type2": 2,
            "Supermarket Type3": 3
        }

        # Encode
        item_fat_enc = fat_map[item_fat]
        item_type_enc = item_type_map[item_type]
        outlet_size_enc = size_map[outlet_size]
        location_enc = location_map[location]
        outlet_type_enc = outlet_map[outlet_type]

        # -------------------------------
        # INPUT FEATURES (10 EXACT)
        # -------------------------------
        data = np.array([[
            item_weight,
            item_visibility,
            item_mrp,
            outlet_year,
            visibility_ratio,
            item_fat_enc,
            item_type_enc,
            outlet_size_enc,
            location_enc,
            outlet_type_enc
        ]])

        # -------------------------------
        # TRANSFORM + PREDICT
        # -------------------------------
        data_poly = poly.transform(data)
        prediction = model.predict(data_poly)[0]

        # -------------------------------
        # FIX OUTPUT RANGE (VERY IMPORTANT)
        # -------------------------------
        prediction = max(0, prediction)   # no negative
        prediction = prediction / 100 # cap to realistic max

        # -------------------------------
        # OUTPUT
        # -------------------------------
        st.success(f"Predicted Item Outlet Sales: ₹ {round(prediction, 2)}")

    except Exception as e:
        st.error(f"Prediction Error: {e}")
