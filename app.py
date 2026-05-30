from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os

app = Flask(__name__)

MODEL_PATH = "ecological_matchmaker_model.pkl"
if not os.path.exists(MODEL_PATH):
    print("Model not found. Please run train_model.py first.")
else:
    model = joblib.load(MODEL_PATH)

@app.route("/")
def index():
    try:
        df = pd.read_csv("dataset/freshwater_aquarium_fish_species.csv")
        df = df.dropna(subset=['name'])
        unique_genera = df['taxonomy'].apply(lambda x: str(x).split()[0] if pd.notna(x) else "Unknown").unique()
        unique_genera = sorted([g for g in unique_genera if g != "Unknown" and g != "hybrid"])
    except:
        unique_genera = ["Betta", "Corydoras", "Pterophyllum"]
        
    return render_template("index.html", genera=unique_genera)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        
        temp_max = float(data['temp_max'])
        temp_min = float(data['temp_min'])
        
        if temp_max > 40 or temp_min > 40:
            return jsonify({"success": False, "error": "Water is too hot! No fish can survive temperatures above 40°C."})
        if temp_min <= 0 or temp_max <= 0:
            return jsonify({"success": False, "error": "Water is too cold! No fish can survive frozen water (0°C)."})
        if float(data['ph_min']) < 0 or float(data['ph_max']) > 14:
            return jsonify({"success": False, "error": "pH must be realistically between 0 and 14."})

        input_df = pd.DataFrame({
            'Tank_Size': [float(data['tank_size'])],
            'Temp_Min': [temp_min],
            'Temp_Max': [temp_max],
            'pH_Min': [float(data['ph_min'])],
            'pH_Max': [float(data['ph_max'])],
            'Water_Hardness': [float(data['water_hardness'])],
            'Genus': [data['genus']],
            'Care_Level': [data['care_level']],
            'Diet_Type': [data['diet_type']]
        })
        
        prediction = model.predict(input_df)[0]
        return jsonify({"success": True, "species": prediction})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
