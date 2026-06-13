# ============================================================
# DeepXDE / PINN implementation for 1D Cahn-Hilliard equation
# ============================================================

import os

# Use PyTorch backend for DeepXDE
os.environ["DDE_BACKEND"] = "pytorch"

import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import deepxde as dde


# ============================================================
# 1. Parameters
# ============================================================

output_dir = "deepxde_results"
os.makedirs(output_dir, exist_ok=True)

# Spatial domain: x in [0, 1]
x_min = 0.0
x_max = 1.0

# Time domain: t in [0, T]
T = 0.003

# Physical parameters
M = 1.0
epsilon = 0.02
lambda_ = epsilon**2


# ============================================================
# 2. Initial condition
# ============================================================

def initial_c(x):
    """
    Initial concentration c(x,0).

    We use a deterministic perturbation instead of random noise,
    because PINNs need a fixed formula for the initial condition.
    """
    x_space = x[:, 0:1]

    return (
        0.05 * np.cos(2.0 * np.pi * x_space)
        + 0.02 * np.cos(6.0 * np.pi * x_space)
    )


# ============================================================
# 3. Geometry and time domain
# ============================================================

geom = dde.geometry.Interval(x_min, x_max)
timedomain = dde.geometry.TimeDomain(0.0, T)
geomtime = dde.geometry.GeometryXTime(geom, timedomain)


# ============================================================
# 4. PDE system
# ============================================================

def cahn_hilliard_pde(x, y):
    """
    Network input:
        x[:, 0] = spatial coordinate
        x[:, 1] = time

    Network output:
        y[:, 0] = c(x,t)
        y[:, 1] = mu(x,t)

    PDE system:
        c_t - M * mu_xx = 0
        mu + epsilon^2 * c_xx - (c^3 - c) = 0
    """

    c = y[:, 0:1]
    mu = y[:, 1:2]

    # Time derivative of c
    c_t = dde.grad.jacobian(y, x, i=0, j=1)

    # Second derivative of mu with respect to x
    mu_xx = dde.grad.hessian(y, x, component=1, i=0, j=0)

    # Second derivative of c with respect to x
    c_xx = dde.grad.hessian(y, x, component=0, i=0, j=0)

    # Equation 1: c_t = M * mu_xx
    eq1 = c_t - M * mu_xx

    # Equation 2: mu = -epsilon^2 c_xx + c^3 - c
    eq2 = mu + lambda_ * c_xx - (c**3 - c)

    return [eq1, eq2]


# ============================================================
# 5. Boundary and initial conditions
# ============================================================

def boundary_x(x, on_boundary):
    """
    Spatial boundary: x = 0 or x = 1.
    """
    return on_boundary and (
        dde.utils.isclose(x[0], x_min) or dde.utils.isclose(x[0], x_max)
    )


def initial_time(x, on_initial):
    """
    Initial condition at t = 0.
    """
    return on_initial


# No-flux boundary condition for c:
# dc/dx = 0
bc_c = dde.icbc.NeumannBC(
    geomtime,
    lambda x: np.zeros((len(x), 1)),
    boundary_x,
    component=0,
)

# No-flux boundary condition for mu:
# dmu/dx = 0
bc_mu = dde.icbc.NeumannBC(
    geomtime,
    lambda x: np.zeros((len(x), 1)),
    boundary_x,
    component=1,
)

# Initial condition for c(x,0)
ic_c = dde.icbc.IC(
    geomtime,
    initial_c,
    initial_time,
    component=0,
)


# ============================================================
# 6. Training data
# ============================================================

data = dde.data.TimePDE(
    geomtime,
    cahn_hilliard_pde,
    [bc_c, bc_mu, ic_c],
    num_domain=4000,
    num_boundary=400,
    num_initial=400,
    num_test=1000,
)


# ============================================================
# 7. Neural network
# ============================================================

# Input: (x, t)
# Output: (c, mu)
net = dde.nn.FNN(
    [2] + [64, 64, 64, 64] + [2],
    "tanh",
    "Glorot normal",
)


# ============================================================
# 8. Model training
# ============================================================

model = dde.Model(data, net)

model.compile(
    "adam",
    lr=1e-3,
    loss_weights=[1, 1, 10, 10, 10],
)

start_time = time.time()

losshistory, train_state = model.train(
    iterations=10000,
    display_every=1000,
)

runtime = time.time() - start_time

# Optional second optimization stage
# L-BFGS often improves PINN accuracy after Adam
model.compile("L-BFGS")
losshistory, train_state = model.train()

dde.saveplot(
    losshistory,
    train_state,
    issave=True,
    isplot=False,
    output_dir=output_dir,
)


# ============================================================
# 9. Prediction and plots
# ============================================================

x_values = np.linspace(0.0, 1.0, 300)[:, None]

time_values = [0.0, 0.0005, 0.001, 0.002, 0.003]

plt.figure(figsize=(9, 5))

import pandas as pd

for t in time_values:
    t_values = np.ones_like(x_values) * t
    X = np.hstack((x_values, t_values))

    prediction = model.predict(X)

    c_pred = prediction[:, 0:1]

    plt.plot(x_values[:, 0], c_pred[:, 0], label=f"t = {t:.4f}")

    snapshot_df = pd.DataFrame({
        "x": x_values[:, 0],
        "c": c_pred[:, 0]
    })

    snapshot_df.to_csv(
        f"{output_dir}/deepxde_snapshot_t_{t:.4f}.csv",
        index=False
    )

plt.xlabel("x")
plt.ylabel("c(x,t)")
plt.title("Cahn-Hilliard Phase Separation - DeepXDE PINN 1D")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{output_dir}/concentration_profiles_pinn.png", dpi=300)
plt.close()


# ============================================================
# 10. Save runtime and predictions
# ============================================================

with open(f"{output_dir}/runtime.txt", "w") as f:
    f.write(f"Runtime: {runtime:.4f} seconds\n")
    f.write(f"T: {T}\n")
    f.write(f"epsilon: {epsilon}\n")
    f.write(f"lambda: {lambda_}\n")
    f.write("Network: [2, 64, 64, 64, 64, 2]\n")
    f.write("Optimizer: Adam + L-BFGS\n")

print("\nDeepXDE simulation finished.")
print(f"Results saved in: {output_dir}")
print(f"Runtime: {runtime:.2f} seconds")