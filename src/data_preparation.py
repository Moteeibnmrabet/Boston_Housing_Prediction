# src/data_preparation.py
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

def load_and_split_data(test_size=0.2, random_state=42):
    # Charger le dataset California Housing
    cal_housing = fetch_california_housing(as_frame=True)
    df = cal_housing.frame  # DataFrame complet avec features et target
    df.rename(columns={'MedHouseVal': 'PRICE'}, inplace=True)  # Renommer la cible

    # Séparer features et cible
    X = df.drop('PRICE', axis=1)
    y = df['PRICE']

    # Diviser en train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()
    print("Données préparées avec succès !")
    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
