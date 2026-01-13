# src/train_model.py
from data_preparation import load_and_split_data
from sklearn.linear_model import LinearRegression
import pickle

def train_and_save_model():
    X_train, X_test, y_train, y_test = load_and_split_data()

    # Créer et entraîner le modèle
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Sauvegarder le modèle
    with open("linear_model.pkl", "wb") as f:
        pickle.dump(model, f)

    print("Modèle entraîné et sauvegardé avec succès !")

if __name__ == "__main__":
    train_and_save_model()
