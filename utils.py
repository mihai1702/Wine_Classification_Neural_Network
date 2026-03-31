import math
def product(val):
    p=1
    for v in val:
        p*=v
    return p

def step(z, theta):
    return 1 if z>theta else 0

def sign(z, theta):
    return -1 if z>theta else 0
def sigmoid(z, theta, g):
    return 1/(1+math.exp(-g*(z-theta)))

def tanh(z):
    return math.tanh(z)

def linear(z, a):
    if z < -a:
        return -1
    elif z > a:
        return 1
    else:
        return z / a