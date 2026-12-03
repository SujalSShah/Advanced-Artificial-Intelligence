# P1 - Implementation of simple Perceptron
# P1b - Train on ANC/OR logic gates dataset

import numpy as np
from sklearn.linear_model import Perceptron
 
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
 
and_y = np.array([0, 0, 0, 1])
or_y  = np.array([0, 1, 1, 1])
 
for gate_name, y in [("AND", and_y), ("OR", or_y)]:
    model = Perceptron(max_iter=10, eta0=0.1, random_state=2)
    model.fit(X, y)
    print("\n" + gate_name + " gate")
    for inputs, result in zip(X, model.predict(X)):
        print(inputs, "->", result)
