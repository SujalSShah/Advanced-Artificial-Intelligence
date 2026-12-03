# P1 - Implementation of simple Perceptron
# P1c - Plot decision boundary

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron
 
X = np.array([[1, 1], [2, 1], [1, 2], [4, 4], [5, 4], [4, 5]])
y = np.array([0, 0, 0, 1, 1, 1])
 
model = Perceptron(max_iter=10, eta0=0.1, random_state=1)
model.fit(X, y)
 
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="black")
w1, w2 = model.coef_[0]
b = model.intercept_[0]
x_values = np.linspace(0, 6, 100)
if abs(w2) > 1e-10:
    y_values = -(w1 * x_values + b) / w2
    plt.plot(x_values, y_values, "k--", label="Decision boundary")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Perceptron Decision Boundary")
plt.legend()
plt.grid(True)
plt.show()
