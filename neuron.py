import random

from utils import product, step, sign, sigmoid, tanh, linear


class Neuron:
    def __init__(self, entrance_nr, aggregation_func, activation_func, theta, a, g, learning_rate):
        self.entrance_nr = entrance_nr
        self.aggregation_func = aggregation_func
        self.activation_func = activation_func
        self.theta = theta
        self.a = a
        self.g = g
        self.learning_rate = learning_rate


        self.weights = [random.uniform(-1,1) for i in range(entrance_nr)]
        self.bias = random.uniform(-1,1)
        self.output = 0
        self.delta = 0


    def calculate_aggregated_function(self, inputs):
        set_products = [v * w for v, w in zip(inputs, self.weights)]

        aggregation_function = self.aggregation_func
        if aggregation_function == "Sum":
            aggregated = sum(set_products) + self.bias
        elif aggregation_function == "Product":
            aggregated = product(set_products)
        elif aggregation_function == "Max":
            aggregated = max(set_products)
        elif aggregation_function == "Min":
            aggregated = min(set_products)
        else:
            raise ValueError("Error", "Select a function!")
        return aggregated

    def calculate_activation_function(self, aggregated):
        theta = self.theta
        g = self.g
        a = self.a

        activation_function = self.activation_func
        if activation_function == "Step":
            result = step(aggregated, theta)
        elif activation_function == "Sign":
            result = sign(aggregated, theta)
        elif activation_function == "Sigmoid":
            result = sigmoid(aggregated, theta, g)
        elif activation_function == "Tanh":
            result = tanh(aggregated)
        elif activation_function == "Linear":
            result = linear(aggregated, a)
        else:
            raise ValueError("Error", "Select a function!")
        return result

    def forward(self, inputs):
        aggregated = self.calculate_aggregated_function(inputs)
        self.output = self.calculate_activation_function(aggregated)
        return self.output

    def compute_delta(self, target=None, next_weights=None, next_deltas=None):
        if self.activation_func == "Sigmoid":
            derivative = self.output * (1 - self.output)
        elif self.activation_func == "Tanh":
            derivative = 1 - self.output ** 2
        else:
            derivative = 1
        if target is not None:
            self.delta = (target - self.output) * derivative
        else:
            self.delta= sum(w*d for w, d in zip(next_weights, next_deltas)) * derivative
        return self.delta

    def update_weights(self, inputs):
        for i in range(len(self.weights)):
            self.weights[i] += self.learning_rate * self.delta * inputs[i]
        self.bias +=self.learning_rate * self.delta