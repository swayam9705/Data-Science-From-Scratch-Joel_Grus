from typing import List, Dict, Tuple
from collections import Counter
import math
import matplotlib.pyplot as plt
import random
from .probability import inverse_normal_cdf
from .linear_algebra import Vector, vector_mean, subtract, magnitude, dot
from .statistics import standard_deviation
from .gradient_descent import gradient_step

def bucketize(point: float, bucket_size: float) -> float:
    """Floor the point to the next lower multiple of bucket_size"""
    return math.floor(point / bucket_size) * bucket_size

def make_histogram(
        points: List[float],
        bucket_size: float
    ) -> Dict[float, int]:
    """Buckets the point and counts how many in each bucket"""
    return Counter(bucketize(point, bucket_size)
                   for point in points)

def plot_histogram(
        points: List[float],
        bucket_size: float,
        title: str = ""
    ):
    histogram = make_histogram(points, bucket_size)
    plt.bar(histogram.keys(), histogram.values(), width=bucket_size)
    plt.title(title)
    plt.show()

def random_normal() -> float:
    """Returns a random draw from a standard normal distribution"""
    return inverse_normal_cdf(random.random())

def scale(data: List[Vector]) -> Tuple[float, float]:
    """Returns the mean and standard deviation for each position"""
    dim = len(data)
    means = vector_mean(data)
    stdevs = []

    for i in range(dim):
        std = standard_deviation([vector[i] for vector in data])
        stdevs.append(std)
    
    return means, stdevs

def rescales(data: List[Vector]) -> List[Vector]:
    """
    Rescales the input data so that each position has mean 0 and standard deviation of 1 
    """
    dim = len(data)
    means, stdevs = scale(data)
    rescaled = [v for v in data]

    for v in rescaled:
        for i in range(dim):
            if stdevs[i] > 0:
                v[i] = (v[i] - means[i]) / stdevs[i]
    
    return rescaled

def de_mean(data: List[Vector]) -> List[Vector]:
    """Recenters the data to have mean 0 in every dimension"""
    mean = vector_mean(data)
    return [ subtract(vector, mean) for vector in data ]

def direction(w: Vector) -> Vector:
    """Returns a unit vector in the direction of given vector"""
    mag = magnitude(w)
    return [ w_i / mag for w_i in w ]

def directional_variance(data: List[Vector], w: Vector):
    """Returns the variance of x in the direction of w"""
    w_dir = direction(w)
    result = 0

    for vector in data:
        result += dot(vector, w_dir) ** 2
    
    return result

def directional_variance_gradient(data: List[Vector], w: Vector):
    w_dir = direction(w)
    result_data = []

    for i in range(len(w)):
        sum_ = 0
        for v in data:
            sum_ += 2 * dot(v, w_dir) * v[i]

        result_data.append(sum_)

    return result_data

def first_principal_component(data: List[Vector],
                              n: int = 100,
                              step_size: float = 0.1):
    guess = [1.0] * len(data[0])

    for _ in range(n):
        dv = directional_variance(data, guess)
        gradient = directional_variance_gradient(data, guess)
        guess = gradient_step(guess, gradient, step_size)
    
    return direction(guess)

