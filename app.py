import streamlit as st
import joblib
import numpy as np

# --- Load saved models ---
scaler = joblib.load('scaler.pkl')
kmeans = joblib.load('kmeans.pkl')

# --- Cluster and position mappings from your actual data ---
cluster_labels = {
    0: 'Agile Technical Players',
    1: 'Experienced Professionals',
    2: 'Tall Powerful Players',
    3: 'Young Athletic Players'
}

position_map = {
    0: 'Midfielder',
    1: 'Defender',
    2: 'Defender',
    3: 'Defender'
}

# --- Page config ---
st.set_page_config(page_title="Soccer Player Clustering", page_icon="⚽")

# --- Header ---
st.title("⚽ Soccer Player Cluster Predictor")
st.markdown("Enter a player's physical attributes to predict their cluster and most likely position.")
st.divider()

# --- User inputs ---
age = st.slider("Age", min_value=16, max_value=40, value=22)
height = st.slider("Height (cm)", min_value=155, max_value=210, value=180)
weight = st.slider("Weight (kg)", min_value=55, max_value=110, value=75)

st.divider()

# --- Predict button ---
if st.button("Predict Player Profile"):

    input_data = np.array([[age, height, weight]])
    input_scaled = scaler.transform(input_data)

    cluster_num = kmeans.predict(input_scaled)[0]
    cluster_name = cluster_labels[cluster_num]
    position = position_map[cluster_num]

    st.success("Prediction Complete!")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(label="Cluster", value=cluster_num)
    with col2:
        st.metric(label="Player Profile", value=cluster_name)
    with col3:
        st.metric(label="Most Likely Position", value=position)

    st.divider()
    st.markdown(f"""
    ### Player Summary
    A **{age} year old** player standing **{height}cm** tall and weighing **{weight}kg** 
    most closely resembles the **{cluster_name}** archetype, 
    typically playing as a **{position}**.
    """)
