"""
Definição do modelo de árvore de decisão.
"""

from sklearn.tree import DecisionTreeClassifier


def criar_modelo(max_depth: int = 3):
    """Cria uma árvore de decisão com critério de entropia."""
    return DecisionTreeClassifier(criterion="entropy", max_depth=max_depth, random_state=42)
