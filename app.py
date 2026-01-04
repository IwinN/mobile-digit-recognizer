import joblib
from sklearn import datasets
import random
import sys

# 1. Load the Scikit-Learn Model
try:
    model = joblib.load("digits_model.pkl")
    print("✅ Model loaded successfully!")
except FileNotFoundError:
    print("❌ Error: 'digits_model.pkl' not found. Please run 'train.py' first.")
    sys.exit()

# 2. Load the Dataset (to get real examples)
digits = datasets.load_digits()
images = digits.images
labels = digits.target

# 3. The "App" Loop
def run_terminal_app():
    print("\n" + "="*30)
    print(" 🤖 TERMINAL DIGIT RECOGNIZER")
    print("="*30)
    print("I will pick a random number from the dataset")
    print("and try to guess what it is.\n")

    while True:
        command = input("Press [Enter] to test a number (or type 'q' to quit): ")
        if command.lower() == 'q':
            break

        # Pick a random image index
        idx = random.randint(0, len(images) - 1)
        
        # Get the image data and the real answer
        real_image = images[idx]
        real_label = labels[idx]

        # Flatten it for the model (8x8 -> 64)
        flat_data = real_image.reshape(1, -1) / 16.0

        # Predict!
        prediction = model.predict(flat_data)[0]

        # Show Results
        print(f"\nTarget Number: {real_label}")
        print(f"AI Prediction: {prediction}")
        
        if real_label == prediction:
            print("result: ✅ CORRECT")
        else:
            print("result: ❌ WRONG")
            
        print("-" * 20)

if __name__ == "__main__":
    run_terminal_app()
