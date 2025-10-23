# 💾 Crop Recommendation System using Machine Learning
# Author: AI Assistant
# Date: October 23, 2025

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class CropRecommendationSystem:
    def __init__(self, data_path):
        """Initialize the crop recommendation system with data path"""
        self.data_path = data_path
        self.df = None
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = ['Annual_Rainfall', 'Fertilizer', 'Pesticide', 'Season', 'State']
        
    def load_and_explore_data(self):
        """Load and explore the dataset"""
        print("🔍 Loading and exploring the dataset...")
        
        # Load data
        self.df = pd.read_csv(self.data_path)
        
        print(f"Dataset Shape: {self.df.shape}")
        print(f"Columns: {self.df.columns.tolist()}")
        print("\n📊 Basic Information:")
        print(self.df.info())
        
        print("\n📈 Dataset Statistics:")
        print(self.df.describe())
        
        print("\n🔍 Missing Values:")
        print(self.df.isnull().sum())
        
        print(f"\n🌾 Number of unique crops: {self.df['Crop'].nunique()}")
        print(f"🌍 Number of states: {self.df['State'].nunique()}")
        print(f"🗓️ Seasons: {self.df['Season'].unique()}")
        
        return self.df
    
    def visualize_data(self):
        """Create visualizations for data exploration"""
        print("\n📊 Creating visualizations...")
        
        plt.figure(figsize=(20, 16))
        
        # 1. Top 15 crops by frequency
        plt.subplot(3, 3, 1)
        top_crops = self.df['Crop'].value_counts().head(15)
        plt.barh(range(len(top_crops)), top_crops.values)
        plt.yticks(range(len(top_crops)), top_crops.index)
        plt.title('Top 15 Crops by Frequency')
        plt.xlabel('Count')
        
        # 2. Annual Rainfall distribution
        plt.subplot(3, 3, 2)
        plt.hist(self.df['Annual_Rainfall'], bins=30, alpha=0.7)
        plt.title('Annual Rainfall Distribution')
        plt.xlabel('Annual Rainfall (mm)')
        plt.ylabel('Frequency')
        
        # 3. Fertilizer usage distribution
        plt.subplot(3, 3, 3)
        plt.hist(self.df['Fertilizer'], bins=30, alpha=0.7)
        plt.title('Fertilizer Usage Distribution')
        plt.xlabel('Fertilizer (kg/hectare)')
        plt.ylabel('Frequency')
        
        # 4. Pesticide usage distribution
        plt.subplot(3, 3, 4)
        plt.hist(self.df['Pesticide'], bins=30, alpha=0.7)
        plt.title('Pesticide Usage Distribution')
        plt.xlabel('Pesticide (kg/hectare)')
        plt.ylabel('Frequency')
        
        # 5. Season distribution
        plt.subplot(3, 3, 5)
        season_counts = self.df['Season'].value_counts()
        plt.pie(season_counts.values, labels=season_counts.index, autopct='%1.1f%%')
        plt.title('Crop Distribution by Season')
        
        # 6. Top 10 states by crop diversity
        plt.subplot(3, 3, 6)
        state_diversity = self.df.groupby('State')['Crop'].nunique().sort_values(ascending=False).head(10)
        plt.barh(range(len(state_diversity)), state_diversity.values)
        plt.yticks(range(len(state_diversity)), state_diversity.index)
        plt.title('Top 10 States by Crop Diversity')
        plt.xlabel('Number of Different Crops')
        
        # 7. Correlation heatmap of numeric features
        plt.subplot(3, 3, 7)
        numeric_cols = ['Annual_Rainfall', 'Fertilizer', 'Pesticide', 'Yield', 'Area', 'Production']
        corr_matrix = self.df[numeric_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Correlation Matrix of Numeric Features')
        
        # 8. Rainfall vs Yield scatter plot
        plt.subplot(3, 3, 8)
        plt.scatter(self.df['Annual_Rainfall'], self.df['Yield'], alpha=0.5)
        plt.xlabel('Annual Rainfall (mm)')
        plt.ylabel('Yield')
        plt.title('Annual Rainfall vs Yield')
        
        # 9. Box plot of rainfall by season
        plt.subplot(3, 3, 9)
        seasons = self.df['Season'].unique()
        rainfall_by_season = [self.df[self.df['Season'] == season]['Annual_Rainfall'] for season in seasons]
        plt.boxplot(rainfall_by_season, labels=seasons)
        plt.title('Rainfall Distribution by Season')
        plt.xlabel('Season')
        plt.ylabel('Annual Rainfall (mm)')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('crop_data_exploration.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Visualizations saved as 'crop_data_exploration.png'")
    
    def preprocess_data(self):
        """Preprocess the data for machine learning"""
        print("\n🔧 Preprocessing the data...")
        
        # Clean season column (remove extra spaces)
        self.df['Season'] = self.df['Season'].str.strip()
        
        # Select features and target
        features = self.feature_names.copy()
        target = 'Crop'
        
        # Create a working dataframe
        df_ml = self.df[features + [target]].copy()
        
        # Remove rows with missing values
        df_ml = df_ml.dropna()
        print(f"After removing missing values: {df_ml.shape}")
        
        # Encode categorical variables
        categorical_features = ['Season', 'State']
        for feature in categorical_features:
            le = LabelEncoder()
            df_ml[feature] = le.fit_transform(df_ml[feature])
            self.label_encoders[feature] = le
            print(f"Encoded {feature}: {len(le.classes_)} unique values")
        
        # Encode target variable
        le_target = LabelEncoder()
        df_ml[target] = le_target.fit_transform(df_ml[target])
        self.label_encoders[target] = le_target
        print(f"Encoded {target}: {len(le_target.classes_)} unique values")
        
        # Separate features and target
        X = df_ml[features]
        y = df_ml[target]
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Standardize numeric features
        numeric_features = ['Annual_Rainfall', 'Fertilizer', 'Pesticide']
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        
        X_train_scaled[numeric_features] = self.scaler.fit_transform(X_train[numeric_features])
        X_test_scaled[numeric_features] = self.scaler.transform(X_test[numeric_features])
        
        print(f"Training set shape: {X_train_scaled.shape}")
        print(f"Test set shape: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_model(self, X_train, y_train):
        """Train the Random Forest Classifier"""
        print("\n🤖 Training Random Forest Classifier...")
        
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        print("✅ Model training completed!")
        
        return self.model
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate the trained model"""
        print("\n📊 Evaluating the model...")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        print(f"🎯 Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Classification report
        print("\n📋 Classification Report:")
        target_names = self.label_encoders['Crop'].classes_
        print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))
        
        # Confusion Matrix Visualization
        self.plot_confusion_matrix(y_test, y_pred, target_names)
        
        # Feature Importance
        self.plot_feature_importance()
        
        return accuracy, y_pred
    
    def plot_confusion_matrix(self, y_test, y_pred, target_names):
        """Plot confusion matrix"""
        plt.figure(figsize=(15, 12))
        
        cm = confusion_matrix(y_test, y_pred)
        
        # Show only top 20 crops for better visibility
        top_20_indices = np.argsort(np.diag(cm))[-20:]
        cm_top20 = cm[np.ix_(top_20_indices, top_20_indices)]
        labels_top20 = target_names[top_20_indices]
        
        sns.heatmap(cm_top20, 
                   annot=True, 
                   fmt='d', 
                   cmap='Blues',
                   xticklabels=labels_top20,
                   yticklabels=labels_top20)
        
        plt.title('Confusion Matrix (Top 20 Crops)')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Confusion matrix saved as 'confusion_matrix.png'")
    
    def plot_feature_importance(self):
        """Plot feature importance"""
        plt.figure(figsize=(10, 6))
        
        feature_importance = self.model.feature_importances_
        indices = np.argsort(feature_importance)[::-1]
        
        plt.bar(range(len(feature_importance)), feature_importance[indices])
        plt.title('Feature Importance')
        plt.xlabel('Features')
        plt.ylabel('Importance Score')
        plt.xticks(range(len(feature_importance)), 
                   [self.feature_names[i] for i in indices], 
                   rotation=45)
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Feature importance plot saved as 'feature_importance.png'")
        
        print("\n🔍 Feature Importance Ranking:")
        for i in indices:
            print(f"{self.feature_names[i]}: {feature_importance[i]:.4f}")
    
    def recommend_crop(self, rainfall, fertilizer, pesticide, season, state):
        """
        Recommend the best crop based on input parameters
        
        Parameters:
        rainfall (float): Annual rainfall in mm
        fertilizer (float): Fertilizer usage in kg/hectare
        pesticide (float): Pesticide usage in kg/hectare
        season (str): Growing season
        state (str): State name
        
        Returns:
        str: Recommended crop name
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Please train the model first.")
        
        try:
            # Encode categorical inputs
            season_encoded = self.label_encoders['Season'].transform([season])[0]
            state_encoded = self.label_encoders['State'].transform([state])[0]
            
            # Create input array
            input_features = np.array([[rainfall, fertilizer, pesticide, season_encoded, state_encoded]])
            
            # Standardize numeric features
            input_scaled = input_features.copy()
            numeric_cols_idx = [0, 1, 2]  # rainfall, fertilizer, pesticide indices
            input_scaled[:, numeric_cols_idx] = self.scaler.transform(input_features[:, numeric_cols_idx])
            
            # Make prediction
            predicted_crop_encoded = self.model.predict(input_scaled)[0]
            predicted_crop = self.label_encoders['Crop'].inverse_transform([predicted_crop_encoded])[0]
            
            # Get prediction probability
            probabilities = self.model.predict_proba(input_scaled)[0]
            confidence = np.max(probabilities) * 100
            
            return predicted_crop, confidence
            
        except ValueError as e:
            if "not in" in str(e):
                return f"Error: Unknown season '{season}' or state '{state}'. Please check valid options.", 0
            else:
                raise e
    
    def get_available_options(self):
        """Get available seasons and states"""
        seasons = self.label_encoders['Season'].classes_
        states = self.label_encoders['State'].classes_
        return seasons, states
    
    def run_example_predictions(self):
        """Run some example predictions"""
        print("\n🌾 Example Crop Recommendations:")
        print("=" * 60)
        
        seasons, states = self.get_available_options()
        
        examples = [
            {
                'rainfall': 1500,
                'fertilizer': 100,
                'pesticide': 50,
                'season': 'Kharif',
                'state': 'Maharashtra'
            },
            {
                'rainfall': 800,
                'fertilizer': 200,
                'pesticide': 30,
                'season': 'Rabi',
                'state': 'Punjab'
            },
            {
                'rainfall': 2000,
                'fertilizer': 150,
                'pesticide': 40,
                'season': 'Whole Year',
                'state': 'Kerala'
            },
            {
                'rainfall': 600,
                'fertilizer': 80,
                'pesticide': 25,
                'season': 'Winter',
                'state': 'Rajasthan'
            }
        ]
        
        for i, example in enumerate(examples, 1):
            try:
                crop, confidence = self.recommend_crop(**example)
                print(f"\nExample {i}:")
                print(f"  Input: Rainfall={example['rainfall']}mm, Fertilizer={example['fertilizer']}kg/ha")
                print(f"         Pesticide={example['pesticide']}kg/ha, Season={example['season']}, State={example['state']}")
                print(f"  Recommended Crop: {crop} (Confidence: {confidence:.2f}%)")
            except Exception as e:
                print(f"\nExample {i}: Error - {str(e)}")
        
        print("\n📋 Available Options:")
        print(f"Seasons: {', '.join(seasons)}")
        print(f"States: {', '.join(states[:10])}... (and {len(states)-10} more)")


def main():
    """Main function to run the crop recommendation system"""
    print("🌾 CROP RECOMMENDATION SYSTEM USING MACHINE LEARNING 🌾")
    print("=" * 70)
    
    # Initialize system
    system = CropRecommendationSystem('crop_yield.csv')
    
    # Step 1: Load and explore data
    system.load_and_explore_data()
    
    # Step 2: Visualize data
    system.visualize_data()
    
    # Step 3: Preprocess data
    X_train, X_test, y_train, y_test = system.preprocess_data()
    
    # Step 4: Train model
    system.train_model(X_train, y_train)
    
    # Step 5: Evaluate model
    system.evaluate_model(X_test, y_test)
    
    # Step 6: Run example predictions
    system.run_example_predictions()
    
    print("\n✅ Crop Recommendation System completed successfully!")
    print("📊 Generated files: crop_data_exploration.png, confusion_matrix.png, feature_importance.png")
    
    return system


if __name__ == "__main__":
    # Run the main system
    crop_system = main()
    
    # Interactive prediction example
    print("\n" + "="*70)
    print("🎯 INTERACTIVE CROP RECOMMENDATION")
    print("="*70)
    
    # Get available options
    seasons, states = crop_system.get_available_options()
    
    print("\nYou can now use the recommend_crop function:")
    print("crop_system.recommend_crop(rainfall, fertilizer, pesticide, season, state)")
    print(f"\nAvailable seasons: {list(seasons)}")
    print(f"Available states (first 10): {list(states[:10])}")
    
    # Interactive prediction
    try:
        print("\n🌟 Custom Prediction Example:")
        custom_crop, custom_confidence = crop_system.recommend_crop(
            rainfall=1200, 
            fertilizer=120, 
            pesticide=35, 
            season='Kharif', 
            state='Karnataka'
        )
        print(f"For Karnataka in Kharif season with 1200mm rainfall, 120kg/ha fertilizer, 35kg/ha pesticide:")
        print(f"Recommended Crop: {custom_crop} (Confidence: {custom_confidence:.2f}%)")
    except Exception as e:
        print(f"Error in custom prediction: {e}")