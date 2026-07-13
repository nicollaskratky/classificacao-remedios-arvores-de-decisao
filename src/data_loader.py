"""
Módulo responsável por baixar o dataset (via kagglehub), aplicar o
pré-processamento (label encoding) e dividir em treino/teste.
"""

import kagglehub
from kagglehub import KaggleDatasetAdapter
from sklearn import preprocessing
from sklearn.model_selection import train_test_split


def baixar_dataset():
    """Baixa o drug200.csv do Kaggle via kagglehub e retorna um DataFrame."""
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "prathamtripathi/drug-classification",
        "drug200.csv",
    )
    return df


def preprocessar(df):
    """Converte as colunas categóricas (Sex, BP, Cholesterol) para numéricas."""
    df = df.copy()
    le = preprocessing.LabelEncoder()

    df["Sex"] = le.fit_transform(df["Sex"])
    df["BP"] = le.fit_transform(df["BP"])
    df["Cholesterol"] = le.fit_transform(df["Cholesterol"])

    return df


def dividir_dataset(df, test_size: float = 0.3, seed: int = 3):
    """Separa features (X) e alvo (y), e divide em treino/teste."""
    X = df.drop("Drug", axis=1)
    y = df["Drug"]

    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    return X_treino, X_teste, y_treino, y_teste


if __name__ == "__main__":
    df = baixar_dataset()
    df = preprocessar(df)
    print(df.head())
    print("\nDistribuição da variável alvo (Drug):")
    print(df["Drug"].value_counts())
