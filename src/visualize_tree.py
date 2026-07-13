"""
Visualiza a árvore de decisão treinada e a importância das features.
"""

import os
from io import StringIO

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydotplus
from sklearn.tree import export_graphviz

MODELO_PATH = os.path.join("models", "arvore_drug200.pkl")
TRAIN_SPLIT_PATH = os.path.join("results", "train_split.csv")
ARVORE_SAIDA = os.path.join("results", "graficos", "arvore_drug200.png")
IMPORTANCIA_SAIDA = os.path.join("results", "graficos", "importancia_features.png")


def visualizar_arvore(modelo, nome_features):
    dot_data = StringIO()
    export_graphviz(
        modelo, out_file=dot_data, filled=True,
        feature_names=nome_features, class_names=modelo.classes_,
        rounded=True, special_characters=True,
    )
    graph = pydotplus.graph_from_dot_data(dot_data.getvalue())
    graph.write_png(ARVORE_SAIDA)
    print(f"Árvore salva em: {ARVORE_SAIDA}")


def visualizar_importancia(modelo, nome_features):
    importances = modelo.feature_importances_
    indices = np.argsort(importances)[::-1]

    print("Features na ordem de importância:")
    for f in range(len(nome_features)):
        print(f"{f + 1}. {nome_features[indices[f]]} ({importances[indices[f]]:.6f})")

    plt.figure(figsize=(8, 5))
    plt.title("Ranking das Features", fontsize=16)
    plt.bar(range(len(nome_features)), importances[indices], align="center")
    plt.xticks(range(len(nome_features)), np.array(nome_features)[indices], rotation=45)
    plt.ylabel("Importância", fontsize=14)
    plt.xlabel("Feature", fontsize=14)
    plt.tight_layout()
    plt.savefig(IMPORTANCIA_SAIDA, dpi=150)
    print(f"Gráfico de importância salvo em: {IMPORTANCIA_SAIDA}")


def main():
    modelo = joblib.load(MODELO_PATH)
    train_df = pd.read_csv(TRAIN_SPLIT_PATH)
    nome_features = list(train_df.drop("Drug", axis=1).columns)

    os.makedirs(os.path.dirname(ARVORE_SAIDA), exist_ok=True)
    visualizar_arvore(modelo, nome_features)
    visualizar_importancia(modelo, nome_features)


if __name__ == "__main__":
    main()
