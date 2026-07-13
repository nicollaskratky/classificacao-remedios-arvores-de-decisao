"""
Script de avaliação: carrega o modelo treinado, calcula métricas no
conjunto de teste e treino, e gera a matriz de confusão.
"""

import itertools
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

MODELO_PATH = os.path.join("models", "arvore_drug200.pkl")
TEST_SPLIT_PATH = os.path.join("results", "test_split.csv")
TRAIN_SPLIT_PATH = os.path.join("results", "train_split.csv")
MATRIZ_SAIDA = os.path.join("results", "graficos", "matriz_confusao.png")


def plot_confusion_matrix(cm, classes, title="Matriz de Confusão", cmap=plt.cm.Blues):
    plt.imshow(cm, interpolation="nearest", cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = range(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, cm[i, j], horizontalalignment="center",
                  color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel("Rótulo real")
    plt.xlabel("Rótulo previsto")


def main():
    modelo = joblib.load(MODELO_PATH)

    test_df = pd.read_csv(TEST_SPLIT_PATH)
    train_df = pd.read_csv(TRAIN_SPLIT_PATH)

    X_teste, y_teste = test_df.drop("Drug", axis=1), test_df["Drug"]
    X_treino, y_treino = train_df.drop("Drug", axis=1), train_df["Drug"]

    y_pred_teste = modelo.predict(X_teste)
    y_pred_treino = modelo.predict(X_treino)

    print("ACURÁCIA DA ÁRVORE (DATASET DE TESTE): ", accuracy_score(y_teste, y_pred_teste))
    print(classification_report(y_teste, y_pred_teste))

    print("ACURÁCIA DA ÁRVORE (DATASET DE TREINO): ", accuracy_score(y_treino, y_pred_treino))
    print(classification_report(y_treino, y_pred_treino))

    matriz = confusion_matrix(y_teste, y_pred_teste)
    classes = modelo.classes_

    plt.figure(figsize=(8, 6))
    plot_confusion_matrix(matriz, classes=classes)

    os.makedirs(os.path.dirname(MATRIZ_SAIDA), exist_ok=True)
    plt.savefig(MATRIZ_SAIDA, dpi=150)
    print(f"\nMatriz de confusão salva em: {MATRIZ_SAIDA}")


if __name__ == "__main__":
    main()
