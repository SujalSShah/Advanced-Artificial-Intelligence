import numpy as np
 
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([-1, -1, -1, 1], dtype=float)
 
w = np.zeros(2)
b = 0.0
lr = 0.1
epochs = 50
 
for epoch in range(epochs):
    output = X @ w + b
    error = y - output
    w += lr * (2 / len(X)) * (X.T @ error)
    b += lr * (2 / len(X)) * np.sum(error)
    mse = np.mean((y - (X @ w + b)) ** 2)
    if epoch in [0, 9, 19, 49]:
        print(f"Epoch {epoch + 1}: MSE = {mse:.4f}")
 
print("Final weights:", np.round(w, 3))
print("Final bias:", round(b, 3))
