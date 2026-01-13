# src/evaluate_model.py
from data_preparation import load_and_split_data
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import matplotlib.pyplot as plt

def evaluate_model(model_file="linear_model.pkl"):
    X_train, X_test, y_train, y_test = load_and_split_data()

    # Charger le modèle
    with open(model_file, "rb") as f:
        model = pickle.load(f)

    # Prédictions
    y_pred = model.predict(X_test)

    # Évaluation
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"MSE: {mse:.2f}")
    print(f"R²: {r2:.2f}")

    # Visualisation
    plt.scatter(y_test, y_pred)
    plt.xlabel("Prix réel")
    plt.ylabel("Prix prédit")
    plt.title("Prix réel vs Prix prédit")
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--')
    plt.show()

if __name__ == "__main__":
    evaluate_model()
