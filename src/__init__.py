"""
Trajectory Optimization Core Source Module.

This package contains the physics and mathematical optimization
logic for the low-thrust orbital transfer problem.

Modules:
    - dynamics.py: Defines the 2D orbital mechanics and state derivatives.
    - optimizer.py: Formulates the Non-Linear Programming (NLP) problem via CasADi.
"""

from .dynamics import OrbitalDynamics
from .optimizer import TrajectoryOptimizer

__all__ = ["OrbitalDynamics", "TrajectoryOptimizer"]