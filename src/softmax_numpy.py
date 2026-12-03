"""Multinomial logistic (softmax) regression implemented from scratch in NumPy,
trained by full-batch gradient descent on class-weighted cross-entropy + L2."""
import numpy as np
class SoftmaxRegression:
    def __init__(self, lr=0.5, epochs=1500, lam=1e-3, class_weight=True):
        self.lr, self.epochs, self.lam, self.cw = lr, epochs, lam, class_weight
    @staticmethod
    def _softmax(Z):
        Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)
    def fit(self, X, y):
        n, d = X.shape; K = int(y.max()) + 1; Y = np.eye(K)[y]
        w = n / (K * np.bincount(y, minlength=K)) if self.cw else np.ones(K)
        sw = w[y][:, None]; self.W = np.zeros((d, K)); self.b = np.zeros(K); self.loss_ = []
        for _ in range(self.epochs):
            P = self._softmax(X @ self.W + self.b)
            self.loss_.append(-np.mean(sw[:, 0] * np.log(P[np.arange(n), y] + 1e-12)) + 0.5*self.lam*np.sum(self.W**2))
            G = sw * (P - Y) / n                      # dL/dZ
            self.W -= self.lr * (X.T @ G + self.lam * self.W)
            self.b -= self.lr * G.sum(0)
        return self
    def predict_proba(self, X): return self._softmax(X @ self.W + self.b)
