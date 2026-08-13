import casadi as ca

class OrbitalDynamics:
    def __init__(self):
        # Non-dimensional constants for numerical stability
        self.mu = 1.0          # Standard gravitational parameter
        self.Isp_g0 = 1.2      # Effective exhaust velocity (scaled)
        self.T_max = 0.05      # Maximum thrust (scaled)
        
    def get_model(self):
        """
        Builds and returns the CasADi symbolics for state, control, and dynamics.
        """
        # 1. Define State Variables (x)
        r = ca.SX.sym('r')
        theta = ca.SX.sym('theta')
        vr = ca.SX.sym('vr')
        vt = ca.SX.sym('vt')
        m = ca.SX.sym('m')
        x = ca.vertcat(r, theta, vr, vt, m)
        
        # 2. Define Control Variables (u)
        ur = ca.SX.sym('ur')
        ut = ca.SX.sym('ut')
        umag = ca.SX.sym('umag')
        u = ca.vertcat(ur, ut, umag)
        
        # 3. Define ODEs (f(x, u))
        r_dot = vr
        theta_dot = vt / r
        vr_dot = (vt**2)/r - self.mu/(r**2) + ur/m
        vt_dot = -vr*vt/r + ut/m
        m_dot = -umag / self.Isp_g0
        
        x_dot = ca.vertcat(r_dot, theta_dot, vr_dot, vt_dot, m_dot)
        
        # 4. Create CasADi function mapping (x, u) -> (x_dot)
        f = ca.Function('f', [x, u], [x_dot], ['x', 'u'], ['x_dot'])
        
        return x, u, f