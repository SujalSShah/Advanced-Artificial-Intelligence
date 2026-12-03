# P1 - Implementation of simple Perceptron
# P1a - Implement binary classification using Perceptron

import numpy as np
from sklearn.linear_model import Perceptron
 
# Two features and two classes: 0 and 1
X = np.array([[1, 1], [2, 1], [1, 2], [4, 4], [5, 4], [4, 5]])
y = np.array([0, 0, 0, 1, 1, 1])
 
model = Perceptron(max_iter=10, eta0=0.1, random_state=1)
model.fit(X, y)
 
test_points = np.array([[1.5, 1.5], [4.5, 4.5]])
predictions = model.predict(test_points)
 
print("Predictions:", predictions)
print("Training accuracy:", model.score(X, y))
