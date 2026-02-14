from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load the model
model = joblib.load('iris_model.pkl')

species_mapping = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica",
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    features = np.array(data['input']).reshape(1, -1)
    prediction_num = int(model.predict(features)[0])
    species = species_mapping[prediction_num]
    return jsonify({'prediction': species})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=80)
