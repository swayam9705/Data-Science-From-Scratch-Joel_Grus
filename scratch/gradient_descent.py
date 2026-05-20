from typing import Callable, Iterator, TypeVar, List
import math
import random
from .linear_algebra import Vector, distance, add, multiply_scalar, vector_mean

def difference_quotient(f: Callable[[float], float], x: float, h=0.01) -> float:
    """Returns the derivate of function _f_ at point _x_"""
    return (f(x + h) - f(x)) / h

def square(x: float) -> float:
    return x * x

def square_derivative(x: float) -> float:
    return 2 * x

def partial_difference_quotient(
    f: Callable[[Vector], float],
    v: Vector,
    i: int,
    h = 0.0001
) -> float:
    """Returns the i-th partial difference quotient of f at v"""
    w = [v_j + (h if j == h else 0)
            for j, v_j in enumerate(v)
        ]
    
    return (f(w) - f(v)) / h

def gradient_step(v: Vector, gradient: Vector, step_size: float) -> Vector:
    """Moves `step_size` in the `gradient` direction from v"""
    assert len(v) == len(gradient), "vector and gradient are different lengths"
    step = multiply_scalar(gradient, step_size)
    return add(v, step)

def sum_of_squares_gradient(v: Vector) -> Vector:
    return [2 * v_i for v_i in v]

def linear_gradient(x: float, y: float, theta: Vector):
    slope, intercept = theta
    predicted = slope * x + intercept
    error = predicted - y

    return [ 2 * x * error, 2 * error]    

T = TypeVar("T")

def minibatches(dataset: List[T],
                batch_size = 100,
                shuffle: bool  = True) -> Iterator[List[T]]:
    batch_starts = [start for start in range(0, len(dataset), batch_size)]
    
    if shuffle: random.shuffle(batch_starts)

    for start in batch_starts:
        yield dataset[start: start + batch_size]


if __name__ == "__main__":
    # v = [random.uniform(-10, 10) for _ in range(3)]
    # epochs = 1000

    # for epoch in range(epochs):
    #     grad = sum_of_squares_gradient(v)
    #     v = gradient_step(v, grad, -0.01)

    # print(v) 
    # assert distance(v, [0, 0, 0]) < 0.001, "The model is not accurate"


    inputs = [(x, 20 * x + 5) for x in range(-50, 50)]
    theta = [ random.uniform(-10, 10), random.uniform(-10, 10)]
    learning_rate = 0.001

    for epoch in range(5000):
        grad = vector_mean([linear_gradient(x, y, theta) for x, y in inputs])
        theta = gradient_step(theta, grad, -learning_rate)
    
