import joblib

# Load model
model = joblib.load("model/iris_model.pkl")

# Example input: [sepal length, sepal width, petal length, petal width]
sample_input = [[6.1, 2.8, 4.7, 1.2]]

prediction = model.predict(sample_input)
print("Predicted Class:", prediction)
