"""
This file contains all the functions required to perform linear algebric operations
"""

from typing import List, Tuple, Callable
import math

# Vectors and Vector operations

Vector = List[float]

def add(v: Vector, w: Vector) -> Vector:
    """Adds the corresponding elements of the vectors"""
    assert len(v) == len(w), "different length"

    return [v_i + w_i for (v_i, w_i) in zip(v, w)]

def subtract(v: Vector, w: Vector) -> Vector:
    """Subtracts the corresponding elements of the vectors"""
    assert len(v) == len(w)
    return [ v_i - w_i for (v_i, w_i) in zip(v, w)]

def multiply_scalar(v: Vector, k: float) -> Vector:
    """Multiplies each element by a scalar k"""
    assert v, "No vector provided"
    return [ v_i * k for v_i in v]

def vector_sum(vectors: List[Vector]) -> Vector:
    """Sums the corresponding elements of the vectors
    [a1, b1, c1],
    [a2, b2, c2],
    [a3, b3, c3]

    vector_sum = [a_sum, b_sum, c_sum] 
    """
    assert vectors, "No vectors provided"
    num_elements = len(vectors[0])

    assert all(len(v) == num_elements for v in vectors), "different sizes"
    
    result = []
    for i in range(num_elements):
        result.append(sum(vector[i] for vector in vectors))
    
    return result

def vector_mean(vectors: List[Vector]) -> Vector:
    """Computes the average of corresponding elements
    [a1, b1, c1],
    [a2, b2, c2],
    [a3, b3, c3]

    vector_mean = [a_mean, b_mean, c_mean]
    """
    assert vectors, "no vectors provided"
    n = len(vectors)
    return multiply_scalar(vector_sum(vectors), 1 / n)

assert vector_mean([[1, 3], [4, 5]]) == [2.5, 4]

def dot(v: Vector, w: Vector) -> float:
    """Computes v_1 * w_1 + v_2 * w_2 + ... + v_n * w_n"""
    assert len(v) == len(w)
    return sum(v_i * w_i for (v_i, w_i) in zip(v, w))


def sum_of_squares(v: Vector) -> float:
    assert v, "No vector provided"
    return dot(v, v)

def magnitude(v: Vector) -> float:
    assert v, "No vector provided"
    return math.sqrt(sum_of_squares(v))

def squared_distance(v: Vector, w: Vector) -> float:
    return sum_of_squares(subtract(v, w))

def distance(v: Vector, w: Vector) -> float:
    return magnitude(subtract(v, w))

# Matrix and Its operations

Matrix = List[List[float]]

def shape(A: Matrix) -> Tuple:
    """Returns the number of rows and columns"""
    rows = len(A)
    cols = len(A[0]) if A else 0
    return (rows, cols)

def get_row(A: Matrix, i: int) -> Vector:
    """Returns the i-th row of the matrix (as a vector)"""
    return A[i]

def get_columns(A: Matrix, i: int) -> Vector:
    """Returns the i-th column of the matrix (as a vector)"""
    return [ A[r][i] for r in range(len(A))]

def make_matrix(num_rows: int, num_cols: int, entry_func: Callable[[int, int], float]) -> Matrix:
    """Returns a num_rows x num_cols matrix whose (i, j)-th entry is entry_func(i, j)"""

    return [
        [ entry_func(i, j) for j in range(num_cols)]
        for i in range(num_rows)
    ]


def identity_matrix(n: int) -> Matrix:
    return make_matrix(n, n, lambda x, y: int(x == y))
