import casadi as ca
import numpy as np
from .dynamics import OrbitalDynamics

class TrajectoryOptimizer:
    def __init__(self, N=100, tf=50.0):
        self.N = N       # Number of control intervals
        self.tf = tf     # Total time of flight (non-dimensional)
        self.dt = tf / N # Time step
        self.dyn = OrbitalDynamics()
        self.x_sym, self.u_sym, self.f = self.dyn.get_model()
        
        # State boundaries
        self.nx = self.x_sym.shape[0]
        self.nu = self.u_sym.shape[0]

    def build_rk4_integrator(self):
        """Builds a Runge-Kutta 4 integrator step for the dynamics."""
        x = ca.SX.sym('x', self.nx)
        u = ca.SX.sym('u', self.nu)
        
        k1 = self.f(x, u)
        k2 = self.f(x + self.dt/2 * k1, u)
        k3 = self.f(x + self.dt/2 * k2, u)
        k4 = self.f(x + self.dt * k3, u)
        x_next = x + self.dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        
        return ca.Function('F_RK4', [x, u], [x_next], ['x', 'u'], ['x_next'])

    def solve(self, x0_val, r_target):
        opti = ca.Opti() # CasADi's optimization environment

        # Decision variables for State and Control trajectories
        X = opti.variable(self.nx, self.N + 1)
        U = opti.variable(self.nu, self.N)
        
        ur = U[0, :]
        ut = U[1, :]
        umag = U[2, :]

        # 1. Objective Function: Minimize energy (integral of u_mag^2)
        opti.minimize(ca.sumsqr(umag))

        # 2. Dynamics Constraints (Multiple Shooting)
        F_step = self.build_rk4_integrator()
        for k in range(self.N):
            opti.subject_to(X[:, k+1] == F_step(X[:, k], U[:, k]))

        # 3. Control Constraints
        # Constraint: ur^2 + ut^2 <= umag^2 prevents square-root singularities at 0 thrust.
        opti.subject_to(ur**2 + ut**2 <= umag**2)
        opti.subject_to(opti.bounded(0, umag, self.dyn.T_max))
        
        # 4. Boundary Conditions
        # Initial State: [r0, theta0, vr0, vt0, m0]
        opti.subject_to(X[:, 0] == x0_val)
        
        # Final State: Reach target circular orbit
        opti.subject_to(X[0, -1] == r_target)                     # Target radius
        opti.subject_to(X[2, -1] == 0)                            # Final radial vel = 0
        opti.subject_to(X[3, -1] == ca.sqrt(self.dyn.mu/r_target)) # Final tangential vel
        opti.subject_to(X[4, -1] >= 0.1)                          # Ensure mass is positive

        # 5. Initial Guess Formulation
        for k in range(self.N + 1):
            opti.set_initial(X[0, k], x0_val[0] + (r_target - x0_val[0]) * (k/self.N))
            opti.set_initial(X[1, k], x0_val[1] + (5 * 2 * np.pi) * (k/self.N)) # Guess 5 revs
            opti.set_initial(X[3, k], x0_val[3])
            opti.set_initial(X[4, k], x0_val[4])

        """
        ======================================================================
        DEEP DIVE: How CasADi and IPOPT handle Jacobians and Hessians here
        ======================================================================
        Under the hood, IPOPT solves the KKT conditions of this NLP using a 
        Primal-Dual Interior Point Method. This requires calculating the gradient
        of the objective, the Jacobian of the constraints, and the Hessian of the 
        Lagrangian: L(x, lambda) = f(x) + lambda^T * g(x).
        
        Traditionally, writing analytical derivatives for an RK4-integrated ODE 
        chain of size N=100 is virtually impossible and numerically approximating
        them via finite differences is painfully slow and inaccurate (O(h) error).

        CasADi generates these derivatives using Algorithmic Differentiation (AD).
        Because we constructed the RK4 step using CasADi SX symbolic graphs, 
        CasADi applies the chain rule fundamentally at the operation level 
        (add, multiply, sin, cos). 

        When we pass the problem to IPOPT, CasADi generates highly optimized C-code 
        equivalents of the exact Jacobian (sparse matrix) and exact Hessian. 
        Because the Hessian is EXACT (not a BFGS approximation), IPOPT achieves 
        quadratic convergence near the optimal solution. 
        ======================================================================
        """
        
        p_opts = {"expand": True} # Expands symbolics for faster AD execution
        s_opts = {"max_iter": 2000, "tol": 1e-6}
        opti.solver('ipopt', p_opts, s_opts)
        
        try:
            sol = opti.solve()
            return sol.value(X), sol.value(U), sol
        except Exception as e:
            print("Solver Failed! Returning debug values.")
            return opti.debug.value(X), opti.debug.value(U), None