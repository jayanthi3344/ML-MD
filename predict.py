# predict.py
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

# Load the training data
data = load_breast_cancer()
X, y = data.data, data.target

# Train a simple model
print("Training a RandomForestClassifier model...")
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Save the model as 'best_model.joblib'
joblib.dump(model, 'best_model.joblib')
print("Model saved successfully as 'best_model.joblib'!")
print("You can now run your prediction cell again.")
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
#Step 1: Load the saved model
def load_model(model_path ="best_model.joblib"):
  model = joblib.load(model_path)
  return model
#Step 2: Create a  reusable prediction function
def make_prediction(model,input_data):
  predictions = model.predict(input_data)
  probabilities = model.predict_proba(input_data)
  result = "Malignant" if predictions[0] == 0 else "Benign"
  return{
      "prediction":result,
      "probabilities":{
      "malignant":probabilities[0][0],
      "benign":probabilities[0][1]
      }
  }
#Step 3: Run a sample prediction when executed directly
if __name__=="__main__":
  model = load_model()
data = load_breast_cancer()
feature_names = data.feature_names
sample_input = dict(zip(feature_names,data.data[0]))
#Modify a few values for demonstration
sample_input["mean radius"] = 15.0
sample_input["mean texture"] = 18.0
sample_input["mean perimeter"] = 100.0
input_df =pd.DataFrame(
  [sample_input],
  columns=feature_names
)
output = make_prediction(model,input_df)
print("Model loaded successfully")
print("\nPrediction:",output["prediction"])
print("\nPredicted Probabilities:")
print("Malignant:",output["probabilities"]["malignant"])
print("Benign:",output["probabilities"]["benign"])
