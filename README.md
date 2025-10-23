# 🌾 Crop Recommendation System using Machine Learning

A comprehensive machine learning project that predicts the best crop to grow based on environmental and agricultural input features using the `crop_yield.csv` dataset.

## 📋 Project Overview

This project implements a Random Forest Classifier to recommend the most suitable crop for cultivation based on:
- Annual Rainfall
- Fertilizer usage
- Pesticide usage
- Season
- State/Location

## 🎯 Features

- **Data Exploration**: Comprehensive analysis of the crop dataset
- **Data Visualization**: Interactive plots showing crop distributions, rainfall patterns, and feature importance
- **Machine Learning Model**: Random Forest Classifier with high accuracy
- **Crop Recommendation**: Function to predict crops based on input parameters
- **Web Interface**: Streamlit app for easy interaction
- **Performance Metrics**: Accuracy scores, classification reports, and confusion matrices

## 📊 Dataset Information

The `crop_yield.csv` dataset contains:
- **Columns**: Year, Season, State, Area, Production, Annual_Rainfall, Fertilizer, Pesticide, Crop
- **Features Used**: Annual_Rainfall, Fertilizer, Pesticide, Season, State
- **Target Variable**: Crop
- **Data Size**: Multiple records across different states and seasons

## 🚀 Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Running the Main System

```bash
python crop_recommendation_system.py
```

### Running the Streamlit Web App

```bash
streamlit run streamlit_app.py
```

## 🔧 Installation & Setup

1. **Clone or download the project files**
2. **Install dependencies**:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn streamlit
   ```
3. **Ensure `crop_yield.csv` is in the project directory**
4. **Run the main script**:
   ```bash
   python crop_recommendation_system.py
   ```

## 📈 Model Performance

- **Algorithm**: Random Forest Classifier
- **Train-Test Split**: 80-20
- **Feature Scaling**: StandardScaler for numeric features
- **Encoding**: LabelEncoder for categorical variables
- **Expected Accuracy**: ~85-95% (varies with dataset)

## 🎮 Usage Examples

### Using the Recommendation Function

```python
# Example crop recommendations
crop = recommend_crop(
    rainfall=1200,      # mm annually
    fertilizer=150,     # kg/hectare
    pesticide=25,       # kg/hectare
    season='Kharif',    # Season
    state='Uttar Pradesh'  # State
)
print(f"Recommended Crop: {crop}")
```

### Web Interface

1. Run: `streamlit run streamlit_app.py`
2. Enter values for:
   - Annual Rainfall (mm)
   - Fertilizer (kg/hectare)
   - Pesticide (kg/hectare)
   - Season (dropdown)
   - State (dropdown)
3. Click "Get Recommendation"
4. View the predicted crop

## 📁 Project Structure

```
crop_recommendation_system/
│
├── crop_recommendation_system.py    # Main ML system
├── streamlit_app.py                 # Web interface
├── crop_yield.csv                   # Dataset
├── requirements.txt                 # Dependencies
└── README.md                        # This file
```

## 🧠 Machine Learning Pipeline

1. **Data Loading**: Load and explore the crop dataset
2. **Data Preprocessing**: 
   - Handle missing values
   - Encode categorical variables (Season, State, Crop)
   - Scale numeric features (Rainfall, Fertilizer, Pesticide)
3. **Model Training**: 
   - Split data (80-20)
   - Train Random Forest Classifier
4. **Model Evaluation**:
   - Accuracy metrics
   - Classification report
   - Confusion matrix
   - Feature importance analysis
5. **Prediction**: Recommend crops for new input data

## 📊 Key Visualizations

- **Crop Distribution**: Bar chart of most common crops
- **Rainfall Distribution**: Histogram of annual rainfall patterns
- **Season Distribution**: Pie chart of seasonal data
- **State Analysis**: Top states by crop production
- **Feature Importance**: Which factors matter most for crop selection
- **Correlation Matrix**: Relationships between numeric features

## 🔍 Key Insights

- **Rainfall** is typically the most important factor
- **State/Location** significantly influences crop suitability
- **Season** plays a crucial role in crop selection
- **Fertilizer and Pesticide** usage affects crop recommendations

## 📱 Streamlit Web App Features

- **User-friendly Interface**: Simple input forms
- **Real-time Predictions**: Instant crop recommendations
- **Interactive Elements**: Dropdowns for categorical inputs
- **Dataset Overview**: Basic statistics and sample data
- **Responsive Design**: Works on different screen sizes

## 🛠️ Technical Details

### Libraries Used
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computations
- **matplotlib**: Data visualization
- **seaborn**: Statistical data visualization
- **scikit-learn**: Machine learning algorithms
- **streamlit**: Web application framework

### Model Configuration
- **Algorithm**: Random Forest Classifier
- **Parameters**: 
  - n_estimators=100
  - max_depth=15
  - min_samples_split=5
  - random_state=42

## 🚨 Important Notes

1. **Data Quality**: Ensure the CSV file is properly formatted
2. **Input Validation**: The system handles invalid inputs gracefully
3. **Categorical Values**: Use exact season and state names from the dataset
4. **Scaling**: Numeric features are automatically scaled during prediction

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📝 License

This project is open source and available under the MIT License.

## 📞 Support

For questions or issues, please create an issue in the repository or contact the development team.

---

**Happy Farming! 🚜🌱**
