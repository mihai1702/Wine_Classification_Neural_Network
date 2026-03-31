
class Layer:
    def __init__(self, neurons):
        self.neurons = neurons
        self.outputs = []
        self.inputs = []

    def forward(self, inputs):
        self.inputs = inputs
        self.outputs = []
        for neuron in self.neurons:
            out = neuron.forward(inputs)
            self.outputs.append(out)
        return self.outputs

    def backward_output_layer(self, targets):
        for neuron, target in zip(self.neurons, targets):
            neuron.compute_delta(target=target)

    def backward_hidden_layer(self, next_layer):
        for i, neuron in enumerate(self.neurons):
            next_weights = [n.weights[i] for n in next_layer.neurons]
            next_deltas = [n.delta for n in next_layer.neurons]
            neuron.compute_delta(next_weights=next_weights, next_deltas=next_deltas)

    def update_weights(self):
        for neuron in self.neurons:
            neuron.update_weights(self.inputs)
