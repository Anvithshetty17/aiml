import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
from crop_recommendation_system import CropRecommendationSystem
import os

st.set_page_config(
    page_title="🌾 Crop Recommendation System",
    page_icon="🌾",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #228B22;
        margin: 1rem 0;
    }
    .result-box {
        background-color: #F0FFF0;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #90EE90;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #FFE4E1;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #FF6B6B;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained crop recommendation model"""
    try:
        # Check if model file exists
        if os.path.exists('crop_model.pkl'):
            with open('crop_model.pkl', 'rb') as f:
                return pickle.load(f)
        else:
            # Train the model if it doesn't exist
            with st.spinner("Training model... This may take a few moments."):
                system = CropRecommendationSystem('crop_yield.csv')
                system.load_and_explore_data()
                X_train, X_test, y_train, y_test = system.preprocess_data()
                system.train_model(X_train, y_train)
                
                # Save the model
                with open('crop_model.pkl', 'wb') as f:
                    pickle.dump(system, f)
                
                return system
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def main():
    # Header
    st.markdown('<h1 class="main-header">🌾 Crop Recommendation System</h1>', unsafe_allow_html=True)
    st.markdown("### Powered by Machine Learning 🤖")
    
    # Load model
    model = load_model()
    
    if model is None:
        st.error("Failed to load the model. Please check your data file.")
        return
    
    # Sidebar for information
    st.sidebar.markdown("## 📖 About")
    st.sidebar.info(
        "This system uses a Random Forest Classifier to recommend "
        "the best crop to grow based on environmental conditions and inputs."
    )
    
    st.sidebar.markdown("## 🌱 Features Used")
    st.sidebar.write("- Annual Rainfall (mm)")
    st.sidebar.write("- Fertilizer Usage (kg/hectare)")
    st.sidebar.write("- Pesticide Usage (kg/hectare)")
    st.sidebar.write("- Growing Season")
    st.sidebar.write("- State/Region")
    
    # Get available options
    try:
        seasons, states = model.get_available_options()
    except Exception as e:
        st.error(f"Error getting options: {str(e)}")
        return
    
    # Main input form
    st.markdown('<h2 class="section-header">🔧 Input Parameters</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌧️ Environmental Factors")
        rainfall = st.number_input(
            "Annual Rainfall (mm)",
            min_value=0.0,
            max_value=5000.0,
            value=1200.0,
            step=50.0,
            help="Average annual rainfall in millimeters"
        )
        
        fertilizer = st.number_input(
            "Fertilizer Usage (kg/hectare)",
            min_value=0.0,
            max_value=1000.0,
            value=120.0,
            step=10.0,
            help="Amount of fertilizer used per hectare"
        )
        
        pesticide = st.number_input(
            "Pesticide Usage (kg/hectare)",
            min_value=0.0,
            max_value=200.0,
            value=35.0,
            step=5.0,
            help="Amount of pesticide used per hectare"
        )
    
    with col2:
        st.subheader("📍 Location & Season")
        season = st.selectbox(
            "Growing Season",
            seasons,
            help="Select the growing season"
        )
        
        state = st.selectbox(
            "State/Region",
            states,
            help="Select your state or region"
        )
        
        # Add some spacing
        st.write("")
        st.write("")
        
        # Prediction button
        predict_button = st.button(
            "🌾 Get Crop Recommendation",
            type="primary",
            use_container_width=True
        )
    
    # Prediction results
    if predict_button:
        try:
            with st.spinner("Analyzing conditions and generating recommendation..."):
                crop, confidence = model.recommend_crop(
                    rainfall=rainfall,
                    fertilizer=fertilizer,
                    pesticide=pesticide,
                    season=season,
                    state=state
                )
            
            st.markdown('<h2 class="section-header">🎯 Recommendation Result</h2>', unsafe_allow_html=True)
            
            if "Error" not in str(crop):
                st.markdown(f"""
                <div class="result-box">
                    <h3 style="color: #2E8B57; margin: 0;">🌟 Recommended Crop: {crop}</h3>
                    <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem;">
                        <strong>Confidence Level: {confidence:.2f}%</strong>
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # Additional information
                st.success(f"Based on your inputs, **{crop}** is the most suitable crop for your conditions!")
                
                # Display input summary
                st.markdown("### 📋 Input Summary")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Rainfall", f"{rainfall} mm")
                    st.metric("Season", season)
                
                with col2:
                    st.metric("Fertilizer", f"{fertilizer} kg/ha")
                    st.metric("State", state)
                
                with col3:
                    st.metric("Pesticide", f"{pesticide} kg/ha")
                    st.metric("Confidence", f"{confidence:.1f}%")
                
            else:
                st.markdown(f"""
                <div class="error-box">
                    <h3 style="color: #DC143C; margin: 0;">❌ Error</h3>
                    <p style="margin: 0.5rem 0 0 0;">{crop}</p>
                </div>
                """, unsafe_allow_html=True)
                
        except Exception as e:
            st.error(f"An error occurred during prediction: {str(e)}")
    
    # Example scenarios
    st.markdown('<h2 class="section-header">💡 Example Scenarios</h2>', unsafe_allow_html=True)
    
    examples = {
        "High Rainfall Region (Kerala)": {
            "rainfall": 2000,
            "fertilizer": 150,
            "pesticide": 40,
            "season": "Whole Year",
            "state": "Kerala"
        },
        "Monsoon Season (Maharashtra)": {
            "rainfall": 1500,
            "fertilizer": 100,
            "pesticide": 50,
            "season": "Kharif",
            "state": "Maharashtra"
        },
        "Winter Crop (Punjab)": {
            "rainfall": 800,
            "fertilizer": 200,
            "pesticide": 30,
            "season": "Rabi",
            "state": "Punjab"
        },
        "Arid Region (Rajasthan)": {
            "rainfall": 600,
            "fertilizer": 80,
            "pesticide": 25,
            "season": "Winter",
            "state": "Rajasthan"
        }
    }
    
    col1, col2 = st.columns(2)
    
    for i, (scenario_name, params) in enumerate(examples.items()):
        col = col1 if i % 2 == 0 else col2
        
        with col:
            st.markdown(f"**{scenario_name}**")
            if st.button(f"Try {scenario_name}", key=f"example_{i}"):
                try:
                    crop, confidence = model.recommend_crop(**params)
                    st.success(f"Recommended: **{crop}** ({confidence:.1f}% confidence)")
                except:
                    st.error("Error in prediction")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "### 🔬 Model Information\n"
        "- **Algorithm**: Random Forest Classifier\n"
        "- **Features**: 5 input parameters\n"
        "- **Training Data**: Historical crop yield data\n"
        "- **Last Updated**: October 2025"
    )
    
    # Display model statistics if available
    if hasattr(model, 'model') and model.model is not None:
        st.markdown("### 📊 Quick Stats")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Available Crops", len(model.label_encoders['Crop'].classes_))
        
        with col2:
            st.metric("States Covered", len(model.label_encoders['State'].classes_))
        
        with col3:
            st.metric("Seasons", len(model.label_encoders['Season'].classes_))

if __name__ == "__main__":
    main()