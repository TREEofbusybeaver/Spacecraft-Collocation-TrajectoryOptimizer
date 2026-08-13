import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.optimizer import TrajectoryOptimizer

def main():
    print("Initializing Trajectory Optimizer...")
    
    # Instantiate Optimizer
    # tf=100 is roughly ~16 LEO periods (non-dimensional time)
    optimizer = TrajectoryOptimizer(N=300, tf=100.0)
    
    # Boundary definitions
    # Initial state: r=1.0, theta=0.0, vr=0.0, vt=1.0 (circular), m=1.0
    x0 = [1.0, 0.0, 0.0, 1.0, 1.0]
    
    # Target radius (e.g., Transfer to an orbit 2.5x larger)
    r_target = 2.5 
    
    print(f"Solving OCP for LEO (r=1) to Target Orbit (r={r_target})...")
    X_opt, U_opt, sol = optimizer.solve(x0, r_target)
    
    if sol is None:
        print("Warning: Using debug values from failed convergence.")

    # --- Data Extraction ---
    r = X_opt[0, :]
    theta = X_opt[1, :]
    mass = X_opt[4, :]
    
    ur = U_opt[0, :]
    ut = U_opt[1, :]
    umag = U_opt[2, :]
    time = np.linspace(0, optimizer.tf, optimizer.N)
    time_state = np.linspace(0, optimizer.tf, optimizer.N + 1)

    # Convert polar to Cartesian for plotting
    x_pos = r * np.cos(theta)
    y_pos = r * np.sin(theta)

    # --- Plotting ---
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(16, 9))

    # 1. Trajectory Plot
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(x_pos, y_pos, color='cyan', linewidth=1.5, label='Transfer Trajectory')
    
    # Central body
    earth = plt.Circle((0, 0), 0.2, color='royalblue', zorder=10)
    ax1.add_patch(earth)
    
    # Initial & Final Orbits
    theta_circ = np.linspace(0, 2*np.pi, 100)
    ax1.plot(x0[0]*np.cos(theta_circ), x0[0]*np.sin(theta_circ), 'w--', alpha=0.5, label='Initial LEO')
    ax1.plot(r_target*np.cos(theta_circ), r_target*np.sin(theta_circ), 'y--', alpha=0.5, label='Target Orbit')
    
    ax1.set_aspect('equal')
    ax1.set_title('Low-Thrust Orbital Transfer (2D)', fontsize=14)
    ax1.set_xlabel('X [DU]')
    ax1.set_ylabel('Y [DU]')
    ax1.legend()
    ax1.grid(True, alpha=0.2)

    # 2. Control Effort Plot
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(time, umag, 'm', label='Thrust Magnitude', linewidth=2)
    ax2.plot(time, ur, 'r--', label='Radial Thrust (ur)')
    ax2.plot(time, ut, 'g--', label='Tangential Thrust (ut)')
    ax2.axhline(optimizer.dyn.T_max, color='w', linestyle=':', label='Max Thrust')
    ax2.set_title('Control History', fontsize=14)
    ax2.set_ylabel('Thrust [TU/DU]')
    ax2.legend()
    ax2.grid(True, alpha=0.2)

    # 3. Mass Depletion Plot
    ax3 = fig.add_subplot(2, 2, 4)
    ax3.plot(time_state, mass, 'y', linewidth=2)
    ax3.set_title('Spacecraft Mass Depletion', fontsize=14)
    ax3.set_xlabel('Time [TU]')
    ax3.set_ylabel('Mass [MU]')
    ax3.grid(True, alpha=0.2)

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    image_path = os.path.join(root_dir, 'result_plot.png')
    
    # Save the figure BEFORE plt.show() so it doesn't save a blank image
    plt.savefig(image_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"\n[DEBUG] Plot successfully saved to: {image_path}")

if __name__ == "__main__":
    main()