# Low-Thrust Trajectory Optimization via Direct Collocation

This repository implements a high-performance numerical solver for calculating the minimum-fuel trajectory of a satellite transferring from a Low Earth Orbit (LEO) to a Higher Earth Orbit using a continuous low-thrust Electric Propulsion system. 

The problem is formulated as a Continuous-Time Optimal Control Problem (OCP) and transcribed into a Non-Linear Programming (NLP) problem using **Direct Multiple Shooting**. The exact Jacobians and Hessians are generated via Algorithmic Differentiation (AD), and the NLP is solved using the **IPOPT** interior-point solver.

![Result Plot](result_plot.png)

## Headline Metrics
- **Convergence:** Optimal Solution Found (96 Iterations).
- **Compute Time:** ~1.05 seconds.
- **Constraint Violation:** `7.94e-07` (Strict adherence to system dynamics).
- **Fuel Efficiency:** The optimizer independently derived a purely tangential (prograde) thrust profile to maximize Delta-V efficiency, leaving 73% of spacecraft mass intact post-transfer.

## Mathematical Formulation

### 1. State and Control Definitions
We define the spacecraft's state in 2D polar coordinates as the vector:

$$
x = [r, \theta, v_r, v_t, m]^T
$$

Where:
- `r`: Radial distance from the central body
- `theta`: True anomaly (polar angle)
- `v_r`: Radial velocity
- `v_t`: Tangential velocity
- `m`: Spacecraft mass

The control vector is defined as:

$$
u = [u_r, u_t, u_{mag}]^T
$$

representing the radial thrust, tangential thrust, and thrust magnitude slack variable.

### 2. System Dynamics
The nonlinear state equations:

$$
\dot{x} = f(x, u)
$$

are evaluated in non-dimensional units (DU, TU, MU) to guarantee a well-conditioned Hessian matrix:

$$
\begin{align*}
\dot{r} &= v_r \\
\dot{\theta} &= \frac{v_t}{r} \\
\dot{v}_r &= \frac{v_t^2}{r} - \frac{\mu}{r^2} + \frac{u_r}{m} \\
\dot{v}_t &= -\frac{v_r v_t}{r} + \frac{u_t}{m} \\
\dot{m} &= -\frac{u_{mag}}{I_{sp} g_0}
\end{align*}
$$

### 3. Optimal Control Problem (OCP)
We seek to find the optimal control trajectory that minimizes the control effort over a fixed time of flight:

$$
u^*(t)
$$

Minimizing the L2 norm of the control yields a strictly convex cost function, aiding rapid Newton-step convergence without bang-bang chattering.

**Cost Function:**

$$
J = \int_{0}^{t_f} u_{mag}^2 \, dt
$$

**Subject to Constraints:**

System Dynamics:

$$
\dot{x}(t) = f(x(t), u(t))
$$

Thrust Magnitude Limit:

$$
u_r^2 + u_t^2 \le u_{mag}^2
$$

Engine Throttle Limit:

$$
0 \le u_{mag} \le T_{max}
$$

Boundary Conditions:

$$
x(0) = x_0, \quad \psi(x(t_f)) = \text{Target Orbit}
$$

*(Note: The bounding of the magnitude constraint creates a convex cone, circumventing the non-differentiable C2 singularity of the square root operator at zero thrust).*

### 4. Pontryagin’s Minimum Principle (PMP)
While we solve this directly via collocation, the indirect foundations rely on PMP. The Hamiltonian is defined as:

$$
H(x, u, \lambda) = u_{mag}^2 + \lambda^T f(x, u)
$$

Where the adjoint variables (costates) are:

$$
\lambda = [\lambda_r, \lambda_\theta, \lambda_{v_r}, \lambda_{v_t}, \lambda_m]^T
$$

The optimal control minimizes the Hamiltonian at every instant:

$$
u^* = \arg\min_{u \in \mathcal{U}} H(x, u, \lambda)
$$

Subject to the adjoint differential equations:

$$
\dot{\lambda} = -\frac{\partial H}{\partial x}
$$

## Architecture
- `src/dynamics.py`: Isolated continuous-time physics models and CasADi symbolic mappings.
- `src/optimizer.py`: RK4 integrator setup, constraint mapping, and IPOPT NLP formulation.
- `notebooks/trajectory_plot.py`: Instantiation, boundary condition definitions, and Matplotlib rendering.

## Dependencies
- `casadi`
- `numpy`
- `matplotlib`