import numpy as np
 
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
target = np.array([-1, -1, -1, 1], dtype=float)  # bipolar AND
 
weights = np.zeros(2)
bias = 0.0
learning_rate = 0.1
 
for epoch in range(30):
    for xi, desired in zip(X, target):
        linear_output = np.dot(xi, weights) + bias
        error = desired - linear_output
        weights += learning_rate * error * xi
        bias += learning_rate * error
 
print("Weights:", np.round(weights, 3))
print("Bias:", round(bias, 3))
linear_outputs = X @ weights + bias
predicted = np.where(linear_outputs >= 0, 1, -1)
print("Predicted:", predicted.tolist())
print("Target:   ", target.astype(int).tolist())
