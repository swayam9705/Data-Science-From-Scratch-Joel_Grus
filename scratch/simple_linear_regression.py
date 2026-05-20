from .linear_algebra import Vector
from typing import Tuple
from .statistics import correlation, standard_deviation, mean, de_mean
import random
from .gradient_descent import gradient_step

def predict(alpha: float, beta: float, x_i: float) -> float:
    return alpha * x_i + beta

def error(alpha: float, beta: float, x_i: float, y_i: float) -> float:
    return predict(alpha, beta, x_i) - y_i

def sum_of_sqerrors(alpha: float, beta: float, x: Vector, y: Vector) -> float:
    return sum(error(alpha, beta, x_i, y_i) ** 2
                    for (x_i, y_i) in zip(x, y))


def least_square_fit(x: Vector, y: Vector) -> Tuple[float, float]:
    """
    Given two vectors x and y
    find the least-square values of alpha and beta
    """
    beta = correlation(x, y) * standard_deviation(y) / standard_deviation(x)
    alpha = mean(y) - beta * mean(x)
    return alpha, beta

def total_sum_of_squares(y: Vector) -> float:
    """the total square variation of y_i's from their means"""
    return sum(v ** 2 for v in de_mean(y))

def r_squared(alpha: float, beta: float, x: Vector, y: Vector) -> float:
    """the fraction of variation in y captured by model, which equals
    1 - the fraction of variation not captured by model"""
    return 1 - (sum_of_sqerrors(alpha, beta, x, y) / total_sum_of_squares(y))