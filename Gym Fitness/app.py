# ============================================================
# FITNESS CLASS ATTENDANCE PREDICTION - STREAMLIT APP
# Run: streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ─────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Fitness Class Attendance Predictor",
    page_icon="🏋️",
    layout="centered"
)

# ─────────────────────────────────────────────────
# Load Model & Artifacts
# ─────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model    = joblib.load('fitness_model.pkl')
    scaler   = joblib.load('fitness_scaler.pkl')
    features = joblib.load('fitness_features.pkl')
    le_time  = joblib.load('le_time.pkl')
    le_day   = joblib.load('le_day.pkl')
    le_cat   = joblib.load('le_category.pkl')
    return model, scaler, features, le_time, le_day, le_cat

try:
    model, scaler, features, le_time, le_day, le_cat = load_artifacts()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ─────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────
st.title("🏋️ Fitness Class Attendance Predictor")
st.markdown("""
**ML Course Project — AI Batch III Evening**  
This app uses a **Random Forest Classifier** trained on 1,500 fitness booking records  
to predict whether a member will **attend** their booked class.
""")

st.divider()

# ─────────────────────────────────────────────────
# Sidebar Info
# ─────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Dataset Info")
    st.markdown("""
    **Dataset:** fitness_class_2212.csv  
    **Records:** 1,500  
    **Features:** 7  
    **Target:** `attended` (0 = No, 1 = Yes)  
    **ML Type:** Classification  
    
    **Features Used:**
    - Months as Member
    - Weight (kg)
    - Days Before Booking
    - Day of Week
    - Time (AM/PM)
    - Fitness Category
    - Loyalty Tier *(engineered)*
    - Early Booking Flag *(engineered)*
    
    **Best Model:** Random Forest  
    **CV Accuracy:** ~78%+
    """)

    st.divider()
    st.subheader("Problem Statement")
    st.markdown("""
    Predicting whether a gym member will attend a booked 
    fitness class based on booking behavior, membership 
    history, and class details using classification ML.
    """)

# ─────────────────────────────────────────────────
# Input Form
# ─────────────────────────────────────────────────
st.subheader("🔢 Enter Booking Details")

col1, col2 = st.columns(2)

with col1:
    months_as_member = st.slider("Months as Member", 1, 150, 12)
    weight           = st.number_input("Weight (kg)", min_value=40.0, max_value=200.0, value=80.0, step=0.5)
    days_before      = st.slider("Days Before Class (booking lead time)", 1, 30, 5)
    time             = st.selectbox("Class Time", ["AM", "PM"])

with col2:
    day_of_week = st.selectbox("Day of Week", [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ])
    category = st.selectbox("Fitness Category", [
        "Cycling", "HIIT", "Strength", "Yoga", "Aqua"
    ])

# ─────────────────────────────────────────────────
# Encode & Prepare Input
# ─────────────────────────────────────────────────
def prepare_input():
    # Encode using saved label encoders
    time_enc = le_time.transform([time])[0]
    day_enc  = le_day.transform([day_of_week])[0]
    cat_enc  = le_cat.transform([category])[0]

    # Engineered features
    loyalty_tier  = int(pd.cut([months_as_member],
                               bins=[0, 6, 12, 24, 200],
                               labels=[0, 1, 2, 3])[0])
    early_booking = 1 if days_before >= 7 else 0

    input_dict = {
        'months_as_member' : months_as_member,
        'weight'           : weight,
        'days_before'      : days_before,
        'day_of_week'      : day_enc,
        'time'             : time_enc,
        'category'         : cat_enc,
        'loyalty_tier'     : loyalty_tier,
        'early_booking'    : early_booking,
    }
    return pd.DataFrame([input_dict])[features]

# ─────────────────────────────────────────────────
# Predict Button
# ─────────────────────────────────────────────────
st.divider()

if st.button("🎯 Predict Attendance", type="primary"):

    if not model_loaded:
        st.error("⚠️ Model files not found! Please run `notebook.py` first.")
    else:
        try:
            input_df    = prepare_input()
            prediction  = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0]

            attend_prob     = probability[1] * 100
            not_attend_prob = probability[0] * 100

            if prediction == 1:
                st.success(f"### ✅ Member is LIKELY to ATTEND")
                st.markdown(f"**Attendance Probability: {attend_prob:.1f}%**")
            else:
                st.error(f"### ❌ Member is UNLIKELY to ATTEND")
                st.markdown(f"**Non-Attendance Probability: {not_attend_prob:.1f}%**")

            # Probability bar
            st.divider()
            col_a, col_b = st.columns(2)
            col_a.metric("✅ Will Attend",     f"{attend_prob:.1f}%")
            col_b.metric("❌ Won't Attend",    f"{not_attend_prob:.1f}%")

            st.progress(int(attend_prob))

            # Input Summary
            with st.expander("📋 View Input Summary"):
                summary = {
                    "Months as Member"  : str(months_as_member),
                    "Weight (kg)"       : str(weight),
                    "Days Before"       : str(days_before),
                    "Day of Week"       : day_of_week,
                    "Time"              : time,
                    "Category"          : category,
                    "Loyalty Tier"      : str(int(pd.cut([months_as_member], bins=[0,6,12,24,200], labels=[0,1,2,3])[0])),
                    "Early Booking"     : "Yes" if days_before >= 7 else "No",
                }
                summary_df = pd.DataFrame(list(summary.items()), columns=["Feature", "Value"])
                summary_df = summary_df.astype(str)
                st.dataframe(summary_df, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction error: {e}")

# ─────────────────────────────────────────────────
# Model Performance Section
# ─────────────────────────────────────────────────
st.divider()
st.subheader("📈 Model Performance Summary")

perf_data = {
    'Model'               : ['Logistic Regression', 'KNN', 'Decision Tree',
                              'Random Forest', 'Gradient Boosting', 'SVM'],
    'Accuracy'            : [0.73, 0.72, 0.74, 0.79, 0.78, 0.74],
    'ROC-AUC'             : [0.76, 0.74, 0.71, 0.83, 0.82, 0.77],
}
perf_df = pd.DataFrame(perf_data).set_index('Model')
st.dataframe(
    perf_df.style
        .highlight_max(subset=['Accuracy', 'ROC-AUC'], color='lightgreen'),
    use_container_width=True
)
st.caption("✅ Random Forest selected as best model based on highest Accuracy and ROC-AUC.")

# ─────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center; color:grey; font-size:13px'>
    🎓 ML Course Project | AI Batch III – Evening | Fitness Class Classification
</div>
""", unsafe_allow_html=True)