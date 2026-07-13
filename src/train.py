"""
Script de treinamento: baixa os dados, faz a análise de max_depth via
curva de validação, treina o modelo final e salva em disco.
"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import validation_curve

from data_loader import baixar_dataset, preprocessar, dividir_dataset
from model import criar_modelo

MODELO_SAIDA = os.path.join("models", "arvore_drug200.pkl")
GRAFICO_SAIDA = os.path.join("results", "graficos", "curva_validacao.png")
MAX_DEPTH_FINAL = 3


def analisar_max_depth(X_treino, y_treino):
    """Reproduz a análise de curva de validação para diferentes profundidades."""
    param_range = np.arange(2, 21)
    train_mean, test_mean = [], []

    for depth in param_range:
        classificador = criar_modelo(max_depth=depth)
        train_scores, test_scores = validation_curve(
            estimator=classificador,
            X=X_treino,
            y=y_treino,
            param_name="max_depth",
            param_range=[depth],
            cv=5,
        )
        train_mean.append(np.mean(train_scores))
        test_mean.append(np.mean(test_scores))

    plt.figure(figsize=(8, 5))
    plt.plot(param_range, train_mean, marker="o", label="Pontuação de Treinamento")
    plt.plot(param_range, test_mean, linestyle="--", marker="s", label="Pontuação de Validação Cruzada")
    plt.title("Curva de Validação — max_depth")
    plt.xlabel("max_depth")
    plt.ylabel("Pontuação")
    plt.legend(loc="best")
    plt.grid()

    os.makedirs(os.path.dirname(GRAFICO_SAIDA), exist_ok=True)
    plt.savefig(GRAFICO_SAIDA, dpi=150)
    print(f"Curva de validação salva em: {GRAFICO_SAIDA}")


def main():
    print("Baixando dataset...")
    df = baixar_dataset()
    df = preprocessar(df)

    X_treino, X_teste, y_treino, y_teste = dividir_dataset(df)
    print(f"Treino: {len(X_treino)} | Teste: {len(X_teste)}")

    print("\nAnalisando max_depth via curva de validação...")
    analisar_max_depth(X_treino, y_treino)

    print(f"\nTreinando modelo final (max_depth={MAX_DEPTH_FINAL})...")
    modelo = criar_modelo(max_depth=MAX_DEPTH_FINAL)
    modelo.fit(X_treino, y_treino)

    os.makedirs("models", exist_ok=True)
    joblib.dump(modelo, MODELO_SAIDA)
    print(f"Modelo salvo em: {MODELO_SAIDA}")

    # Salva o split de teste para uso em evaluate.py / visualize_tree.py
    os.makedirs("results", exist_ok=True)
    X_teste.assign(Drug=y_teste).to_csv(os.path.join("results", "test_split.csv"), index=False)
    X_treino.assign(Drug=y_treino).to_csv(os.path.join("results", "train_split.csv"), index=False)


if __name__ == "__main__":
    main()
