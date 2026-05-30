import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def extract_min_max_temp(temp_str):
    if pd.isna(temp_str):
        return np.nan, np.nan
    
    numbers = [float(x) for x in re.findall(r"(\d+\.?\d*)", str(temp_str))]
    if not numbers:
        return np.nan, np.nan
    
    celsius_nums = []
    for num in numbers:
        if num > 50:
            celsius_nums.append((num - 32) * 5.0/9.0)
        else:
            celsius_nums.append(num)
            
    return min(celsius_nums), max(celsius_nums)

def extract_min_max_ph(ph_str):
    if pd.isna(ph_str):
        return np.nan, np.nan
    numbers = [float(x) for x in re.findall(r"(\d+\.?\d*)", str(ph_str))]
    if not numbers:
        return np.nan, np.nan
    return min(numbers), max(numbers)

def prepare_data(file_path):
    print(f"Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)
    
    df = df.dropna(subset=['name'])
    df['Fish_Species'] = df['name']
    
    df['Genus'] = df['taxonomy'].apply(lambda x: str(x).split()[0] if pd.notna(x) else "Unknown")
    
    df['Temp_Min'], df['Temp_Max'] = zip(*df['temprange'].apply(extract_min_max_temp))
    df['pH_Min'], df['pH_Max'] = zip(*df['phRange'].apply(extract_min_max_ph))
    
    for col in ['Temp_Min', 'Temp_Max', 'pH_Min', 'pH_Max']:
        df[col] = df[col].fillna(df[col].median())

    np.random.seed(42)
    
    df['Tank_Size'] = np.random.choice([5, 10, 20, 30, 55, 75, 100, 150], size=len(df))
    
    df['Water_Hardness'] = np.random.randint(2, 25, size=len(df))
    
    df['Care_Level'] = np.random.choice(['Easy', 'Moderate', 'Difficult'], size=len(df))
    
    df['Diet_Type'] = np.random.choice(['Carnivore', 'Herbivore', 'Omnivore'], size=len(df))
    
    
    return df

def train_ecological_matchmaker(df):
    numeric_features = ['Tank_Size', 'Temp_Min', 'Temp_Max', 'pH_Min', 'pH_Max', 'Water_Hardness']
    categorical_features = ['Genus', 'Care_Level', 'Diet_Type']
    
    X = df[numeric_features + categorical_features]
    y = df['Fish_Species']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    model = Pipeline(steps=[('preprocessor', preprocessor),
                            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))])
    
    print("Training the Ecological Matchmaker Model...")
    model.fit(X_train, y_train)
    
    print("Evaluating Model...")
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    
    return model

if __name__ == "__main__":
    dataset_path = "dataset/freshwater_aquarium_fish_species.csv"
    
    df = prepare_data(dataset_path)
    
    model = train_ecological_matchmaker(df)
    
    joblib.dump(model, "ecological_matchmaker_model.pkl")
    print("Model saved to ecological_matchmaker_model.pkl")
    
    print("\n--- Testing an Example Prediction ---")
    example_input = pd.DataFrame({
        'Tank_Size': [5],
        'Temp_Min': [25.0],
        'Temp_Max': [27.0],
        'pH_Min': [6.5],
        'pH_Max': [7.5],
        'Water_Hardness': [5],
        'Genus': ['Betta'],
        'Care_Level': ['Easy'],
        'Diet_Type': ['Carnivore']
    })
    
    predicted_species = model.predict(example_input)
    print(f"Given Input Features:\n{example_input.iloc[0].to_string()}")
    print(f"\n=> Predicted Fish Species: {predicted_species[0]}")
