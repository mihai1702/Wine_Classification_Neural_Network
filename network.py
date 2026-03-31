import json

from layer import Layer
from neuron import Neuron


class Network:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, inputs):
        layer_input = inputs
        for layer in self.layers:
            layer_output = layer.forward(layer_input)
            layer_input = layer_output
        return layer_output

    def backward(self, targets):
        self.layers[-1].backward_output_layer(targets)
        for i in reversed(range(len(self.layers) - 1)):
            self.layers[i].backward_hidden_layer(self.layers[i + 1])

    def update_weights(self):
        for layer in self.layers:
            layer.update_weights()

    def compute_loss(self, outputs, targets):
        return sum((t - o) ** 2 for t, o in zip(targets, outputs)) / len(targets)

    def train(self, training_data, learning_rate, epochs):
        for epoch in range(epochs):
            total_loss = 0
            for inputs, targets in training_data:
                outputs = self.forward(inputs)
                self.backward(targets)
                self.update_weights()
                total_loss += self.compute_loss(outputs, targets)
            avg_loss = total_loss / len(training_data)
            print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")

    def predict(self, inputs):
        return self.forward(inputs)

    def to_dict(self):
        """Convert network structure and weights to a dictionary."""
        network_data = []
        for layer in self.layers:
            layer_info = []
            for neuron in layer.neurons:
                neuron_info = {
                    "aggregation_func": neuron.aggregation_func,
                    "activation_func": neuron.activation_func,
                    "theta": neuron.theta,
                    "a": neuron.a,
                    "g": neuron.g,
                    "learning_rate": neuron.learning_rate,
                    "weights": neuron.weights,
                    "bias": neuron.bias
                }
                layer_info.append(neuron_info)
            network_data.append(layer_info)
        return network_data

    def save_model(self, filepath):
        """Save the network as JSON."""
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=4)

    @staticmethod
    def load_model(filepath):
        """Load a network from a saved JSON file."""
        with open(filepath, "r") as f:
            data = json.load(f)

        layers = []
        for layer_data in data:
            neurons = []
            for n_data in layer_data:
                neuron = Neuron(
                    entrance_nr=len(n_data["weights"]),
                    aggregation_func=n_data["aggregation_func"],
                    activation_func=n_data["activation_func"],
                    theta=n_data["theta"],
                    a=n_data["a"],
                    g=n_data["g"],
                    learning_rate=n_data["learning_rate"]
                )
                neuron.weights = n_data["weights"]
                neuron.bias = n_data["bias"]
                neurons.append(neuron)
            layers.append(Layer(neurons))

        print("Model loaded successfully.")
        return Network(layers)