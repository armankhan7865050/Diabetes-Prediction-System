from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('diabetes_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            Pregnancies = int(request.form['Pregnancies'])
            Glucose = int(request.form['Glucose'])
            BloodPressure = int(request.form['BloodPressure'])
            SkinThickness = int(request.form['SkinThickness'])
            Insulin = int(request.form['Insulin'])
            BMI = float(request.form['BMI'])
            DiabetesPedigreeFunction = float(request.form['DiabetesPedigreeFunction'])
            Age = int(request.form['Age'])
        except ValueError:
            return render_template('index.html', prediction_text="Invalid input! Please enter valid numbers.")

        # Create array for prediction
        input_data = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                                Insulin, BMI, DiabetesPedigreeFunction, Age]])

        # Predict using the model
        prediction = model.predict(input_data)

        # Generate result text
        result = 'Diabetic' if prediction[0] == 1 else 'Not Diabetic'

        return render_template('index.html', prediction_text=f'Patient is likely to be: {result}')

if __name__ == '__main__':
    app.run(debug=True)
