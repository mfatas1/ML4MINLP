"""
ML4MINLP: Machine Learning for Mixed-Integer Nonlinear Programming

This package implements a machine learning approach to approximate MINLP problems
by training decision trees on constraint feasibility and embedding them into MIP formulations.
"""

__version__ = "1.0.0"

from .model_utils import parse_pyomo_model, identify_nonlinear_constraints, var_bounds_map
from .sampling import sampling
from .tree_training import train_trees_for_all_constraints
from .mip_builder import build_approximating_mip, solve_approximating_mip
from .benchmark_comparison import benchmark_all_methods

__all__ = [
    'parse_pyomo_model',
    'identify_nonlinear_constraints',
    'var_bounds_map',
    'sampling',
    'train_trees_for_all_constraints',
    'build_approximating_mip',
    'solve_approximating_mip',
    'benchmark_all_methods',
]

