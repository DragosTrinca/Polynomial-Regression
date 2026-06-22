import numpy as np
import matplotlib.pyplot as plt
import os
import sys

def create_Xp(x, degree):
    n = len(x)
    Xp = np.zeros((n, degree))
    for i in range(1, degree + 1):
        Xp[:, i - 1] = (x ** i).flatten()
    return Xp

def standardize(Xp):
    means = np.mean(Xp, axis = 0)
    stds = np.std(Xp, axis = 0)

    stds[stds == 0] = 0.00000001

    Xs = (Xp - means) / stds
    return Xs, means, stds

def polynomial_regression(Xs, y, iters = 1000, learning_rate = 0.01):
    n, degree = Xs.shape

    w = np.zeros(degree)
    b = 0

    for it in range(iters):
        y_pr = np.dot(Xs, w) + b
        dw = 2 / n * np.dot(Xs.T, (y_pr - y))
        db = 2 / n * np.sum(y_pr - y)
        w = w - learning_rate * dw
        b = b - learning_rate * db
    return w, b

if os.stat("points").st_size == 0:
    print("points file empty")
    sys.exit()

points = np.loadtxt("points")
x = points[:, 0]
t = np.linspace(np.min(x), np.max(x), 100)
y = points[:, 1]
degree = 3

Xp = create_Xp(x, degree)
Xs, means, stds = standardize(Xp)
w, b = polynomial_regression(Xs, y, iters = 1000, learning_rate = 0.01)

x = Xs[:, 0]

tp = create_Xp(t, degree)
ts = (tp - means) / stds
yt = np.dot(ts, w) + b
t = ts[:, 0]

plt.plot(x, y, 'o')
plt.plot(t, yt)
plt.show()