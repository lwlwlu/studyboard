"""
Нейросеть StudyBoard, написанная вручную на numpy (без готовых ИИ-библиотек).

Архитектура: многослойный перцептрон 10 -> 12 -> 1
  вход:   10 признаков (категория дела, время суток, длительность, ...)
  скрытый слой: 12 нейронов, функция активации tanh
  выход:  1 нейрон, sigmoid -> число от 0 до 1 («насколько человеку подходит
          это время для этого дела»)
Обучение: обратное распространение ошибки (backpropagation) + градиентный спуск,
          функция потерь - бинарная кросс-энтропия.
"""
import numpy as np


class MLP:
    def __init__(self, n_in, n_hid=12, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.5, (n_in, n_hid))
        self.b1 = np.zeros(n_hid)
        self.W2 = rng.normal(0, 0.5, (n_hid, 1))
        self.b2 = np.zeros(1)

    def _forward(self, X):
        H = np.tanh(X @ self.W1 + self.b1)          # скрытый слой
        z = H @ self.W2 + self.b2
        p = 1.0 / (1.0 + np.exp(-z))                 # sigmoid
        return H, p

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self._forward(X)[1].ravel()

    def train(self, X, y, weights=None, epochs=300, lr=1.0):
        """Градиентный спуск. weights - важность каждого примера."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        w = np.ones((len(X), 1)) if weights is None else np.asarray(weights, dtype=float).reshape(-1, 1)
        wsum = w.sum()
        for _ in range(epochs):
            H, p = self._forward(X)
            dz = (p - y) * w / wsum                  # градиент ошибки по выходу
            dW2 = H.T @ dz
            db2 = dz.sum(axis=0)
            dA = (dz @ self.W2.T) * (1 - H ** 2)     # ошибка, прошедшая назад через tanh
            dW1 = X.T @ dA
            db1 = dA.sum(axis=0)
            self.W1 -= lr * dW1
            self.b1 -= lr * db1
            self.W2 -= lr * dW2
            self.b2 -= lr * db2
        _, p = self._forward(X)
        eps = 1e-9
        loss = -(w * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))).sum() / wsum
        return float(loss)

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ("W1", "b1", "W2", "b2")}

    @classmethod
    def from_dict(cls, d):
        m = cls(len(d["W1"]), len(d["b1"]))
        for k in ("W1", "b1", "W2", "b2"):
            setattr(m, k, np.array(d[k], dtype=float))
        return m
