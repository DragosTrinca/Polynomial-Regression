import numpy as np
import math

reading = True
while reading:
    f = input("Enter number of points (2-100): ")
    try:
        f = float(f)
        reading = False
    except:
        print("Enter a valid number")

n = math.floor(f)
if n < 2:
    n = 2
if n > 100:
    n = 100

np.random.seed(1)
x = np.random.rand(n)
w1 = 5 * np.random.rand()
w2 = 5 * np.random.rand()
w3 = 5 * np.random.rand()
noise = 5 * np.random.rand(n)

y = x * w1 + (x ** 2).flatten() * w2 + (x ** 3).flatten() * w3 + noise

points = np.stack((x, y), axis = 1)
np.savetxt("points", points)
print("Points generated")
