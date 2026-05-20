from scratch.linear_algebra import Vector, dot
import math
from typing import List

def step_function(x: float) -> float:
    return 1.0 if x >= 0 else 0

def perceptron_output(weights: Vector, bias: float, x: Vector) -> float:
    """Returns 1 if perceptron 'fires', 0 if not"""
    calc = dot(weights, x) + bias
    return step_function(calc)


def sigmoid(t: float) -> float:
    return 1 / (1 + math.exp(-t))

# We then calculate the output as
def neuron_output(weights: Vector, inputs: Vector) -> float:
    return sigmoid(dot(weights, inputs))


def feed_forward(neural_network: List[List[Vector]],
                 input_vector: Vector) -> List[Vector]:
    """
    Feeds the input vectorr through the neural network.
    Returns the outputs of all layers (not just the last one). 
    """

    outputs: List[Vector] = []

    for layer in neural_network:
        output = []
        for weights in layer:
            output.append(neuron_output(weights, input_vector + [1]))

        outputs.append(output)
        input_vector = output
    
    return outputs

def sqerror_gradients(network: List[List[Vector]],
                      input_vector: Vector,
                      target_vector: Vector) -> List[List[Vector]]:
    """Given a neural network, an input vector, and a target vector, make a prediction and compute the gradient of the squared error loss with respect to the neuron weights"""

    hidden_outputs, outputs = feed_forward(network, input_vector)

    # gradients with respect to output neuron pre-activation
    output_deltas = [
        output * (1 - output) * (output - target)
        for (output, target) in zip(outputs, target_vector)
    ]

    # gradient with respect to output neuron weights
    output_grads = [
        [output_deltas[i] * hidden_output
         for hidden_output in hidden_outputs + [1]]
         for i, output_neuron in enumerate(network[-1])
    ]

    # gradients with respect to hidden neuron pre-activation outputs
    hidden_deltas = [hidden_output * (1 - hidden_output) * dot(output_deltas, [n[i] for n in network[-1]])
                     for i, hidden_output in enumerate(hidden_outputs)]

    # gradients with respect to hidden neuron weights
    hidden_grads = [[hidden_deltas[i] * input for input in input_vector + [1]]
                    for i, hidden_neuron in enumerate(hidden_outputs)]
    
    return [ hidden_grads, output_grads ]