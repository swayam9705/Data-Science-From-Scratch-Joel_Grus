import math
from typing import List
from collections import Counter
import matplotlib.pyplot as plt
from random import randint
from .linear_algebra import sum_of_squares, dot

def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs)

def _median_odd(xs: List[float]) -> float:
    """If len(xs) is odd, the median is the middle value"""
    return sorted(xs)[len(xs) // 2]

def _median_even(xs: List[float]) -> float:
    """If len(xs) is even, then median is the average of middle two values"""
    n = len(xs)
    sorted_xs = sorted(xs)
    return (sorted_xs[n // 2 - 1] + sorted_xs[n // 2]) / 2  # Note: Fixed indexing

def median(xs: List[float]) -> float:
    if len(xs) % 2 == 0:
        return _median_even(xs)
    return _median_odd(xs)

def quantile(xs: List[float], p: float) -> float:
    """Returns the p-th percentile value in the data"""
    p_index = int(len(xs) * p)
    return sorted(xs)[p_index]

def mode(x: List[float]) -> List[float]:
    """Returns the list of modes"""
    counts = Counter(x)
    max_counts = max(counts.values())
    return [ x_i for x_i in counts if counts[x_i] == max_counts]

def data_range(xs: List[float]) -> float:
    """Returns the difference between the largest and smallest value"""
    return max(xs) - min(xs)

def de_mean(xs: List[float]) -> List[float]:
    """Translate xs by subtracting its mean"""
    x_bar = mean(xs)
    return [ x - x_bar for x in xs]


def variance(xs: List[float]) -> float:
    """Almost the average squared deviation from the mean"""
    assert len(xs) >= 2, "variance requires at least two elements"

    n = len(xs)
    return sum_of_squares(de_mean(xs)) / (n - 1)

def standard_deviation(xs: List[float]) -> float:
    """The standard deviation is the square root of the variance"""
    return math.sqrt(variance(xs))

def interquartile_range(xs: List[float]) -> float:
    """Returns the distance between the 1st (25%-tile) and 3rd (75%-tile) quartile"""
    return quantile(xs, 0.75) - quantile(xs, 0.25)

def covariance(xs: List[float], ys: List[float]) -> float:
    assert len(xs) == len(ys), "xs and ys should be same length"

    return dot(de_mean(xs), de_mean(ys)) / (len(xs) - 1)

def correlation(xs: List[float], ys: List[float]) -> float:
    """Measures how much xs and ys vary in tandem about their means"""
    stddev_x = standard_deviation(xs)
    stddev_y = standard_deviation(ys)
    if stddev_x > 0 and stddev_y > 0:
        return covariance(xs, ys) / stddev_x / stddev_y
    else:
        return 0