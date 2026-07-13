# 💊 Classificação de Medicamentos com Árvore de Decisão

> Árvore de decisão que prevê qual medicamento (entre 5 opções) deve ser prescrito a um paciente com base em dados clínicos e demográficos, com análise de curva de validação, importância de features e visualização da árvore.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/177xzxJ8c5GxKBKvtLH3MRdkLTidbz33m?usp=sharing)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.x-orange)
![Status](https://img.shields.io/badge/status-concluído-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📌 Motivação

Escolher o medicamento correto para um paciente depende de diversos fatores clínicos (pressão arterial, colesterol, níveis de sódio/potássio, idade, sexo). Este projeto usa uma **árvore de decisão,** um modelo interpretável por natureza, para prever qual entre 5 medicamentos é mais indicado, servindo como estudo de caso de classificação multiclasse aplicada à área da saúde, com foco em **interpretabilidade** (visualização da árvore e importância de features).

---

## 📊 Dataset

- **Fonte:** [Drug Classification (Kaggle)](https://www.kaggle.com/datasets/prathamtripathi/drug-classification), arquivo `drug200.csv`, baixado automaticamente via `kagglehub`
- **Tamanho:** 200 registros, 6 colunas (5 features + 1 target)
- **Features:** `Age`, `Sex`, `BP` (pressão arterial), `Cholesterol`, `Na_to_K` (razão sódio/potássio no sangue)
- **Target:** `Drug` 5 classes, **desbalanceadas**:

  | Classe | Registros |
  |---|---|
  | DrugY | 91 |
  | drugX | 54 |
  | drugA | 23 |
  | drugC | 16 |
  | drugB | 16 |

- **Pré-processamento:** `Sex`, `BP` e `Cholesterol` (categóricas) convertidas para numéricas via `LabelEncoder`
- **Divisão:** 70% treino / 30% teste (`random_state=3`)

> ⚠️ O dataset **não está versionado** neste repositório. É baixado automaticamente via `kagglehub` na primeira execução.

---

## 🧠 Modelo

- **Algoritmo:** `DecisionTreeClassifier` (scikit-learn)
- **Critério:** entropia (ganho de informação)
- **Profundidade máxima:** `max_depth=3`

A profundidade foi escolhida a partir de uma **curva de validação** (`validation_curve`, `cv=5`), testando `max_depth` de 2 a 20 e comparando pontuação de treino vs. validação cruzada, além de acompanhar a entropia média dos nós, para evitar uma árvore excessivamente complexa (overfitting) ou rasa demais (underfitting).

---

## 📈 Resultados

| Métrica | Teste | Treino |
|---|---|---|
| Acurácia | **81.67%** | 92.86% |

A diferença entre treino e teste indica um **overfitting moderado,** esperado dado o tamanho pequeno do dataset (200 registros) e o desbalanceamento de classes, mas não crítico como em modelos mais complexos.

**Relatório de classificação (teste):**

| Classe | Precisão | Recall | F1-score | Suporte |
|---|---|---|---|---|
| DrugY | 0.96 | 1.00 | 0.98 | 22 |
| drugA | 1.00 | 1.00 | 1.00 | 7 |
| drugB | 1.00 | 1.00 | 1.00 | 5 |
| drugC | 0.33 | 1.00 | 0.50 | 5 |
| drugX | 1.00 | 0.48 | 0.65 | 21 |

**Principal fonte de erro:** confusão entre `drugX` e `drugC`. 10 dos 21 casos reais de `drugX` foram classificados como `drugC` (ver matriz de confusão em `results/graficos/matriz_confusao.png` após rodar `evaluate.py`).

### 🔑 Importância das features

| Ranking | Feature | Importância |
|---|---|---|
| 1º | `Na_to_K` | 56.2% |
| 2º | `BP` | 27.3% |
| 3º | `Age` | 10.6% |
| 4º | `Cholesterol` | 5.9% |
| 5º | `Sex` | 0.0% |

A razão sódio/potássio (`Na_to_K`) domina a decisão do modelo, seguida da pressão arterial. **`Sex` teve importância nula,** tendo a possibilidade de remoção desta característica em uma versão futura do modelo.

### 🌳 Visualização da árvore

![](results/graficos/arvore_decisao.png)

---

## 🚀 Como rodar o projeto

### Opção 1 — Google Colab (recomendado)
Clique no badge "Open in Colab" no topo deste README.

### Opção 2 — Localmente

```bash
# Clonar o repositório
git clone https://github.com/SEU_USUARIO/SEU_REPOSITORIO.git
cd SEU_REPOSITORIO

# Criar ambiente virtual (opcional, mas recomendado)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Instalar dependências
pip install -r requirements.txt

# Treinar o modelo (baixa o dataset automaticamente via kagglehub)
python src/train.py

# Avaliar o modelo e gerar gráficos (matriz de confusão, importância de features, árvore)
python src/evaluate.py
python src/visualize_tree.py
```

> 💡 `pydotplus` depende do binário `graphviz` instalado no sistema (`apt install graphviz` no Linux, `brew install graphviz` no Mac).
> Para baixar o dataset via `kagglehub` localmente, você precisa de uma conta no Kaggle com `kaggle.json` configurado. No Colab isso funciona sem configuração extra.

---

## 📁 Estrutura do Projeto

```
.
├── notebooks/
│   └── Aprendizado_de_Maquina_T1_Remedios.ipynb   # Notebook original
├── src/
│   ├── data_loader.py       # Download (kagglehub) + encoding + split
│   ├── model.py               # Definição e treino da árvore de decisão
│   ├── train.py                # Pipeline completo de treino + validação de max_depth
│   ├── evaluate.py             # Métricas, relatório e matriz de confusão
│   └── visualize_tree.py       # Visualização da árvore + importância de features
├── models/                     # Modelo treinado (.pkl) — não versionado
├── results/graficos/           # Gráficos gerados (curva de validação, matriz, árvore)
├── requirements.txt
└── README.md
```

---

## 🔮 Possíveis Melhorias

- [ ] Remover a feature `Sex` (importância nula) e reavaliar o modelo
- [ ] Tratar o desbalanceamento de classes (ex: `class_weight='balanced'`, SMOTE)
- [ ] Comparar com outros modelos (Random Forest, Gradient Boosting) para ver se o ganho de performance compensa a perda de interpretabilidade
- [ ] Validação cruzada mais robusta (k-fold repetido) dado o tamanho pequeno do dataset
- [ ] Investigar por que `drugX` e `drugC` são frequentemente confundidos 
---

## ⚠️ Limitações

- Dataset pequeno (apenas 200 registros), o que limita a capacidade de generalização e a confiabilidade estatística das métricas.
- Classes desbalanceadas (`drugB` e `drugC` com apenas 16 exemplos cada) tornam a avaliação dessas classes menos robusta, mesmo com bons números de precisão/recall.
- Modelo interpretável, mas simples (profundidade 3), o que pode não capturar relações mais complexas entre features.

---

## 🛠️ Tecnologias

- Python 3.10
- scikit-learn
- pandas, numpy
- matplotlib
- pydotplus + graphviz
- kagglehub

---
