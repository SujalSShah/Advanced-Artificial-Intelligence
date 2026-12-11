import numpy as np
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.metrics import accuracy_score
 
X = np.array([[1, 1], [2, 1], [1, 2], [4, 4], [5, 4], [4, 5]])
y = np.array([0, 0, 0, 1, 1, 1])
 
per = Perceptron(max_iter=10, random_state=0)
per.fit(X, y)
per_pred = per.predict(X)
 
# A single linear neuron trained with squared-error optimization is used
# as an ADALINE-style comparison.
Xb = np.c_[X, np.ones(len(X))]
target = np.where(y == 1, 1.0, -1.0)
theta = np.zeros(3)
lr = 0.01
for _ in range(2000):
    error = target - Xb @ theta
    theta += lr * (2 / len(X)) * (Xb.T @ error)
 
adaline_scores = Xb @ theta
adaline_pred = (adaline_scores >= 0).astype(int)
 
print("Perceptron accuracy:", accuracy_score(y, per_pred))
print("ADALINE-style accuracy:", accuracy_score(y, adaline_pred))
