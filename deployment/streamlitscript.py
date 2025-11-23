import streamlit as st
import pandas as pd
import numpy as np
import joblib
import datetime
import os

# =========================================
# 1. Page Configuration & Styling
# =========================================
st.set_page_config(
    page_title="Retail Return Predictor",
    page_icon="🛍️",
    layout="wide"
)

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { 
        width: 100%; 
        background-color: #4CAF50; 
        color: white; 
        font-weight: bold; 
        border-radius: 8px;
        height: 50px;
    }
    .metric-card {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# =========================================
# 2. Load Models
# =========================================
@st.cache_resource
def load_models():
    """
    Loads the pre-trained models and scalers.
    Expected files must be in the same directory as this script.
    """
    required_files = [
        'neural_network_pipeline.pkl', 
        'kmeans_model.pkl', 
        'kmeans_scaler.pkl'
    ]
    
    # Check if files exist
    missing_files = [f for f in required_files if not os.path.exists(f)]
    if missing_files:
        st.error(f"❌ Error: The following model files are missing: {', '.join(missing_files)}")
        st.warning("Please run your Jupyter Notebook to generate and save these files first.")
        st.stop()

    try:
        # Load the artifacts
        main_pipeline = joblib.load('neural_network_pipeline.pkl')
        kmeans_model = joblib.load('kmeans_model.pkl')
        kmeans_scaler = joblib.load('kmeans_scaler.pkl')
        return main_pipeline, kmeans_model, kmeans_scaler
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

# Load everything once
model_pipeline, kmeans_model, kmeans_scaler = load_models()

# =========================================
# 3. Sidebar: User Input
# =========================================
st.sidebar.header("Customer & Order Profile")

def get_user_input():
    # --- Demographics ---
    st.sidebar.subheader("Demographics")
    gender = st.sidebar.selectbox("Gender", ['Male', 'Female', 'Other'])
    age = st.sidebar.slider("Age", 18, 90, 30)
    city = st.sidebar.selectbox("City", [
        'Ankara', 'Istanbul', 'Izmir', 'Antalya', 'Bursa', 
        'Adana', 'Konya', 'Mersin', 'Gaziantep', 'Diyarbakir'
    ])
    
    # --- Transaction Details ---
    st.sidebar.markdown("---")
    st.sidebar.subheader("Order Details")
    product_cat = st.sidebar.selectbox("Category", [
        'Books', 'Home & Garden', 'Sports', 'Food', 'Beauty', 
        'Fashion', 'Electronics', 'Toys', 'Clothing'
    ])
    payment_method = st.sidebar.selectbox("Payment", [
        'Digital Wallet', 'Credit Card', 'Bank Transfer', 'Debit Card', 'Cash'
    ])
    device_type = st.sidebar.selectbox("Device", ['Mobile', 'Desktop', 'Tablet'])
    
    date_input = st.sidebar.date_input("Order Date", datetime.date.today())
    
    # --- Financials ---
    st.sidebar.markdown("---")
    st.sidebar.subheader("Financials")
    unit_price = st.sidebar.number_input("Unit Price ($)", min_value=1.0, value=50.0, step=0.5)
    quantity = st.sidebar.number_input("Quantity", min_value=1, value=1, step=1)
    discount = st.sidebar.number_input("Discount ($)", min_value=0.0, value=0.0, step=0.5)
    
    # Auto-calculate Total Amount (as done in the notebook)
    total_amount = (unit_price * quantity) - discount
    st.sidebar.info(f"💰 Total Amount: ${total_amount:.2f}")

    # --- Session Behavior ---
    st.sidebar.markdown("---")
    st.sidebar.subheader("Behavior Metrics")
    session_duration = st.sidebar.slider("Session Duration (mins)", 1, 120, 15)
    pages_viewed = st.sidebar.slider("Pages Viewed", 1, 50, 5)
    rating = st.sidebar.slider("Customer Rating (1-5)", 1, 5, 4)
    delivery_days = st.sidebar.number_input("Delivery Time (Days)", 1, 30, 3)

    # Store in a dictionary with keys matching the Training Columns EXACTLY
    user_data = {
        'Age': age,
        'Gender': gender,
        'City': city,
        'Product_Category': product_cat,
        'Payment_Method': payment_method,
        'Device_Type': device_type,
        'Unit_Price': unit_price,
        'Quantity': quantity,
        'Discount_Amount': discount,
        'Total_Amount': total_amount,
        'Session_Duration_Minutes': session_duration,
        'Pages_Viewed': pages_viewed,
        'Delivery_Time_Days': delivery_days,
        'Customer_Rating': rating,
        # Date Feature Engineering
        'Month': date_input.month,
        'DayOfWeek': date_input.weekday()
    }
    
    return pd.DataFrame([user_data])

input_df = get_user_input()

# =========================================
# 4. Main App Layout
# =========================================

st.title("🛍️ Customer Return Prediction System")
st.markdown("Use this tool to predict if a customer is likely to return for another purchase.")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Customer Data Snapshot")
    st.dataframe(input_df, hide_index=True)
    
    # --- STEP 1: K-Means Clustering ---
    # We must predict the 'Behavior_Cluster' first, because the Neural Network expects it as an input.
    
    # Define the exact features used for KMeans during training
    kmeans_features = ['Total_Amount', 'Session_Duration_Minutes', 'Pages_Viewed', 'Quantity']
    
    try:
        # Extract subset and scale
        kmeans_subset = input_df[kmeans_features]
        kmeans_subset_scaled = kmeans_scaler.transform(kmeans_subset)
        
        # Predict Cluster
        cluster_pred = kmeans_model.predict(kmeans_subset_scaled)[0]
        
        # Add the cluster to the input dataframe (The NN pipeline needs this!)
        input_df['Behavior_Cluster'] = cluster_pred
        
        # Display Cluster Info
        st.info(f"**Customer Segmentation:** Assigned to Behavior Cluster `{cluster_pred}` based on activity metrics.")
        
    except Exception as e:
        st.error(f"Error during Clustering Step: {e}")
        st.stop()

with col2:
    st.subheader("Prediction")
    
    # Make the button prominent
    predict_btn = st.button("Analyze Customer")

    if predict_btn:
        with st.spinner("Analyzing patterns..."):
            try:
                # --- STEP 2: Neural Network Prediction ---
                # The 'model_pipeline' handles OneHotEncoding and Scaling automatically
                
                prediction_class = model_pipeline.predict(input_df)[0]
                prediction_prob = model_pipeline.predict_proba(input_df)[0][1] # Probability of Class 1 (Returning)

                st.divider()
                
                # Visualize the Result
                if prediction_class == 1:
                    st.success("## ✅ Returning Customer")
                    st.metric(label="Probability of Return", value=f"{prediction_prob:.1%}")
                    st.progress(prediction_prob)
                    st.write("This customer shows strong signals of loyalty.")
                else:
                    st.error("## ❌ Churn Risk")
                    st.metric(label="Probability of Return", value=f"{prediction_prob:.1%}")
                    st.progress(prediction_prob)
                    st.write("This customer is unlikely to purchase again. Consider offering a discount or survey.")

            except Exception as e:
                st.error(f"Prediction Error: {e}")
                st.write("Debug Info:", input_df.columns.tolist())