"""Modelos de referencia de la Etapa 1 (sección IV.E) que no trae scikit-learn tal cual.

- Trivial: clasificador de mayoría y aleatorio estratificado. Fijan el piso (AUC 0.5).
- PLTR (Dumitrescu et al. [21]): regresión logística penalizada con reglas sacadas de
  árboles de 1 y 2 niveles. Captura no linealidades y sigue siendo legible: cada
  regla es un "si X > a y Z <= b".
"""
import itertools

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer
from sklearn.tree import DecisionTreeClassifier


def mayoria():
    return DummyClassifier(strategy='most_frequent')


def aleatorio(semilla=0):
    return DummyClassifier(strategy='stratified', random_state=semilla)


class PLTR(BaseEstimator, ClassifierMixin):
    """Penalised Logistic Tree Regression, versión compacta.

    1. Toma las `top` variables con mejor AUC individual dentro del entrenamiento.
    2. Por cada una, un árbol de 1 nivel da una regla; por cada par, un árbol de 2 niveles da sus hojas como reglas.
    3. Ajusta una logística L1 con las variables originales transformadas más las reglas; la L1 descarta las que no sirven.
    """

    def __init__(self, top=12, C=.05, min_hoja=30, semilla=0):
        self.top, self.C, self.min_hoja, self.semilla = top, C, min_hoja, semilla

    def _reglas(self, X):
        cols = []
        for (i, j, nodo_reglas) in self.reglas_:
            hojas = nodo_reglas.apply(X[:, [i] if j is None else [i, j]])
            for h in self.hojas_[(i, j)]:
                cols.append((hojas == h).astype(float))
        return np.column_stack(cols) if cols else np.empty((len(X), 0))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.imp_ = SimpleImputer(strategy='median').fit(X)
        Xi = self.imp_.transform(X)
        aucs = []
        for k in range(Xi.shape[1]):
            a = roc_auc_score(y, Xi[:, k]) if np.ptp(Xi[:, k]) > 0 else .5
            aucs.append(abs(a - .5))
        elegidas = list(np.argsort(aucs)[::-1][:self.top])
        self.reglas_, self.hojas_ = [], {}
        for i in elegidas:
            t = DecisionTreeClassifier(max_depth=1, min_samples_leaf=self.min_hoja, random_state=self.semilla).fit(Xi[:, [i]], y)
            self.reglas_.append((i, None, t)); self.hojas_[(i, None)] = np.unique(t.apply(Xi[:, [i]]))[:1]
        for i, j in itertools.combinations(elegidas, 2):
            t = DecisionTreeClassifier(max_depth=2, min_samples_leaf=self.min_hoja, random_state=self.semilla).fit(Xi[:, [i, j]], y)
            self.reglas_.append((i, j, t)); self.hojas_[(i, j)] = np.unique(t.apply(Xi[:, [i, j]]))
        self.qt_ = QuantileTransformer(n_quantiles=200, output_distribution='normal', random_state=self.semilla).fit(Xi)
        Z = np.column_stack([self.qt_.transform(Xi), self._reglas(Xi)])
        self.lr_ = LogisticRegression(penalty='l1', solver='liblinear', C=self.C, class_weight='balanced', max_iter=2000).fit(Z, y)
        self.classes_ = self.lr_.classes_
        self.n_reglas_usadas_ = int((self.lr_.coef_[0, Xi.shape[1]:] != 0).sum())
        return self

    def predict_proba(self, X):
        Xi = self.imp_.transform(np.asarray(X, dtype=float))
        return self.lr_.predict_proba(np.column_stack([self.qt_.transform(Xi), self._reglas(Xi)]))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= .5).astype(int)
