import joblib
from sklearn.neural_network import MLPClassifier
from sklearn import datasets
from sklearn.model_selection import train_test_split

print("1. Loading tiny dataset...")
# Load the 8x8 digit dataset built into scikit-learn
digits = datasets.load_digits()

# Flatten the images: (Number of samples, 8x8) -> (Samples, 64)
# Scale data: The dataset is 0-16, we scale to 0-1 for better training
X = digits.images.reshape((len(digits.images), -1)) / 16.0
y = digits.target

# Split data to test accuracy later
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("2. Training Neural Network...")
# A simple Multi-Layer Perceptron (Neural Network)
# hidden_layer_sizes=(100,) means one layer with 100 neurons
model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# Check accuracy
accuracy = model.score(X_test, y_test)
print(f"Training Complete! Accuracy: {accuracy * 100:.2f}%")

print("3. Saving Model...")
joblib.dump(model, "digits_model.pkl")
print("Success! Saved as 'digits_model.pkl'")
