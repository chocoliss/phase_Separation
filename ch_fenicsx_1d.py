import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mpi4py import MPI
from petsc4py import PETSc

import ufl
import basix.ufl
from dolfinx import mesh, fem, log
from dolfinx.fem.petsc import NonlinearProblem

# ============================================================
# 1. Parameters
# ============================================================

comm = MPI.COMM_WORLD
rank = comm.rank

# 1D domain [0, 1]
nx = 100

# Time parameters
T = 0.003
dt = 1e-5
num_steps = int(T / dt)

# Physical parameters
M = 1.0
epsilon = 0.02
lambda_ = epsilon**2

# Theta method parameter
# theta = 0.5 gives Crank-Nicolson
theta = 0.5

# Output folder
output_dir = "fenicsx_results"
if rank == 0:
    os.makedirs(output_dir, exist_ok=True)


# ============================================================
# 2. Mesh and function spaces
# ============================================================

domain = mesh.create_interval(comm, nx, [0.0, 1.0])

# Linear Lagrange element P1
P1 = basix.ufl.element("Lagrange", domain.basix_cell(), 1)

# Mixed element: one variable for c and one variable for mu
mixed_element = basix.ufl.mixed_element([P1, P1])

V = fem.functionspace(domain, mixed_element)


# ============================================================
# 3. Define functions
# ============================================================

# Current solution: u = (c, mu)
u = fem.Function(V)

# Previous solution: u0 = (c0, mu0)
u0 = fem.Function(V)

# Split current and previous solutions
c, mu = ufl.split(u)
c0, mu0 = ufl.split(u0)

# Test functions
q, v = ufl.TestFunctions(V)


# ============================================================
# 4. Initial condition
# ============================================================

def initial_c(x):
    x_space = x[0]
    return (
        0.05 * np.cos(2.0 * np.pi * x_space)
        + 0.02 * np.cos(6.0 * np.pi * x_space)
    )

# Set initial c
u.sub(0).interpolate(initial_c)

# Set initial mu = 0
u.sub(1).interpolate(lambda x: np.zeros(x.shape[1]))

u.x.scatter_forward()

# Copy initial condition to previous solution
u0.x.array[:] = u.x.array
u0.x.scatter_forward()


# ============================================================
# 5. Weak formulation
# ============================================================

# Midpoint value of chemical potential
mu_mid = (1.0 - theta) * mu0 + theta * mu

# Derivative of double-well potential
# f(c) = 1/4 (c^2 - 1)^2
# f'(c) = c^3 - c
dfdc = c**3 - c

dx = ufl.dx(domain)

# Equation 1:
# dc/dt = M * Delta(mu)
F0 = (c - c0) * q * dx + dt * M * ufl.dot(ufl.grad(mu_mid), ufl.grad(q)) * dx

# Equation 2:
# mu = -epsilon^2 Delta(c) + c^3 - c
F1 = mu * v * dx - dfdc * v * dx - lambda_ * ufl.dot(ufl.grad(c), ufl.grad(v)) * dx

# Full nonlinear residual
F = F0 + F1


# ============================================================
# 6. Nonlinear solver
# ============================================================

petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_atol": 1e-8,
    "snes_rtol": 1e-6,
    "snes_stol": 1e-8,
    "snes_max_it": 25,
    "ksp_type": "preonly",
    "pc_type": "lu",
}

problem = NonlinearProblem(
    F,
    u,
    bcs=[],
    petsc_options_prefix="ch_",
    petsc_options=petsc_options,
)

log.set_log_level(log.LogLevel.WARNING)


# ============================================================
# 7. Utility functions
# ============================================================

def compute_mass_and_energy():
    mass_form = fem.form(c * dx)

    energy_density = (
        0.5 * lambda_ * ufl.dot(ufl.grad(c), ufl.grad(c))
        + 0.25 * (c**2 - 1.0)**2
    )

    energy_form = fem.form(energy_density * dx)

    mass_local = fem.assemble_scalar(mass_form)
    energy_local = fem.assemble_scalar(energy_form)

    mass = comm.allreduce(mass_local, op=MPI.SUM)
    energy = comm.allreduce(energy_local, op=MPI.SUM)

    return mass, energy


def get_c_solution():
    c_function = u.sub(0).collapse()
    x = c_function.function_space.tabulate_dof_coordinates()[:, 0]
    values = c_function.x.array.copy()

    order = np.argsort(x)
    return x[order], values[order]


# ============================================================
# 8. Time loop
# ============================================================

history = []
snapshots = {}

save_times = [0.0, 0.0005, 0.001, 0.002, 0.003]
save_steps = [int(t / dt) for t in save_times]

start_time = time.time()

if rank == 0:
    print("Starting FEniCSx Cahn-Hilliard simulation...")
    print(f"Number of time steps: {num_steps}")

for step in range(num_steps + 1):
    current_time = step * dt

    if step > 0:
        problem.solve()
        u.x.scatter_forward()

        n_iter = problem.solver.getIterationNumber()
        converged_reason = problem.solver.getConvergedReason()
        converged = converged_reason > 0

        # Update previous solution
        u0.x.array[:] = u.x.array
        u0.x.scatter_forward()
    else:
        n_iter = 0
        converged = True

    mass, energy = compute_mass_and_energy()
    history.append([current_time, mass, energy, n_iter, converged])

    if step in save_steps:
        x_values, c_values = get_c_solution()
        snapshots[current_time] = (x_values, c_values)

    if rank == 0 and step % 50 == 0:
        print(
            f"step={step:04d}, "
            f"t={current_time:.5f}, "
            f"mass={mass:.6e}, "
            f"energy={energy:.6e}, "
            f"Newton iterations={n_iter}, "
            f"converged={converged}"
        )

end_time = time.time()
runtime = end_time - start_time

if rank == 0:
    print(f"Simulation finished in {runtime:.2f} seconds")


# ============================================================
# 9. Save results
# ============================================================

if rank == 0:
    # Save mass and energy history
    df = pd.DataFrame(
        history,
        columns=["time", "mass", "energy", "newton_iterations", "converged"]
    )

    df.to_csv(f"{output_dir}/fenicsx_history.csv", index=False)

    # Plot concentration snapshots
    plt.figure(figsize=(9, 5))

    for t, (x_values, c_values) in snapshots.items():
        plt.plot(x_values, c_values, label=f"t = {t:.4f}")

    plt.xlabel("x")
    plt.ylabel("c(x,t)")
    plt.title("Cahn-Hilliard Phase Separation - FEniCSx 1D")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/concentration_profiles.png", dpi=300)
    plt.close()

    # Plot energy evolution
    plt.figure(figsize=(9, 5))
    plt.plot(df["time"], df["energy"])
    plt.xlabel("time")
    plt.ylabel("energy")
    plt.title("Energy Evolution - FEniCSx")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/energy_evolution.png", dpi=300)
    plt.close()

    # Plot mass evolution
    plt.figure(figsize=(9, 5))
    plt.plot(df["time"], df["mass"])
    plt.xlabel("time")
    plt.ylabel("mass")
    plt.title("Mass Conservation - FEniCSx")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/mass_conservation.png", dpi=300)
    plt.close()

    with open(f"{output_dir}/runtime.txt", "w") as f:
        f.write(f"Runtime: {runtime:.4f} seconds\n")
        f.write(f"Number of mesh intervals: {nx}\n")
        f.write(f"Number of time steps: {num_steps}\n")
        f.write(f"dt: {dt}\n")
        f.write(f"epsilon: {epsilon}\n")
        f.write(f"lambda: {lambda_}\n")

    print("\nSaved files:")
    print(f"- {output_dir}/fenicsx_history.csv")
    print(f"- {output_dir}/concentration_profiles.png")
    print(f"- {output_dir}/energy_evolution.png")
    print(f"- {output_dir}/mass_conservation.png")
    print(f"- {output_dir}/runtime.txt")

        # Save snapshots as CSV for comparison
    for t, (x_values, c_values) in snapshots.items():
        snapshot_df = pd.DataFrame({
            "x": x_values,
            "c": c_values
        })
        snapshot_df.to_csv(
            f"{output_dir}/fenicsx_snapshot_t_{t:.4f}.csv",
            index=False
        )