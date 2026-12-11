
# Hodgkin-Huxley neuron
# Reproduces Lecture 2 slides 49 and 50
import numpy as np
import matplotlib.pyplot as plt
from parameter_hudgkin_huxley import (
    E_K, E_NA, E_L, G_MAX_NA, G_MAX_K, G_L,
    C, INPUT, TOTAL_TIME, DT, RANGE_T,
    U_INIT, N_INIT, M_INIT, H_INIT
)

import os

# Gating rate functions
def beta_n(u):
    return 0.125 * np.exp(-u / 80.0)

def alpha_n(u):
    if np.isscalar(u):
        if abs(u - 10.0) < 1e-8:
            return 0.1
        return 0.01 * (10.0 - u) / np.expm1((10.0 - u) / 10.0)

    return np.array([alpha_n(value) for value in u])


def alpha_m(u):
    if np.isscalar(u):
        if abs(u - 25.0) < 1e-8:
            return 1.0
        return 0.1 * (25.0 - u) / np.expm1((25.0 - u) / 10.0)

    return np.array([alpha_m(value) for value in u])

def beta_m(u):
    return 4.0 * np.exp(-u / 18.0)

def alpha_h(u):
    return 0.07 * np.exp(-u / 20.0)

def beta_h(u):
    return 1.0 / (1.0 + np.exp((30.0 - u) / 10.0))


def hudgkin_huxley_neuron():
    # INITIALIZE STATES
    # Voltage (in terms of u = v_m + 65)
    u = np.zeros(RANGE_T)
    u[0] = U_INIT

    # n
    n = np.zeros(RANGE_T)
    n[0] = N_INIT

    # m
    m = np.zeros(RANGE_T)
    m[0] = M_INIT

    # h
    h = np.zeros(RANGE_T)
    h[0] = H_INIT

    # Time
    time = np.arange(RANGE_T) * DT # in ms

    for t in range(RANGE_T - 1):
        # Ionic currents
        i_na = G_MAX_NA * m[t]**3 * h[t] * (u[t] - E_NA)
        i_k = G_MAX_K * n[t]**4 * (u[t] - E_K)
        i_l = G_L * (u[t] - E_L)

        # Update variables
        du_dt = (INPUT - i_na - i_k - i_l) / C
        dn_dt = alpha_n(u[t]) * (1 - n[t]) - beta_n(u[t]) * n[t]
        dm_dt = alpha_m(u[t]) * (1 - m[t]) - beta_m(u[t]) * m[t]
        dh_dt = alpha_h(u[t]) * (1 - h[t]) - beta_h(u[t]) * h[t]

        # Euler update
        u[t + 1] = u[t] + DT * du_dt
        n[t + 1] = n[t] + DT * dn_dt
        m[t + 1] = m[t] + DT * dm_dt
        h[t + 1] = h[t] + DT * dh_dt

    # Convert to displayed membrane voltage
    v = u - 65.0

    return time, v, n, m, h


time, v, n, m, h = hudgkin_huxley_neuron()

output_dir = "/Users/phoebezhou/Desktop/fading_memory/outputs/Hudgkin_Huxley"
os.makedirs(output_dir, exist_ok=True)

# Membrane voltage
plt.figure(figsize=(10, 4))
plt.plot(time, v)
plt.xlabel("Time (ms)")
plt.ylabel("Membrane potential (mV)")
plt.title("Hodgkin-Huxley Membrane Voltage")
plt.savefig(
    os.path.join(output_dir, "hudgkin_huxley_membrane_voltage.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# Gating variables over time
plt.figure(figsize=(10, 4))
plt.plot(time, n, label="n")
plt.plot(time, m, label="m")
plt.plot(time, h, label="h")
plt.xlabel("Time (ms)")
plt.ylabel("Gating variable")
plt.title("Hodgkin-Huxley Gating Variables")
plt.legend()
plt.savefig(
    os.path.join(output_dir, "hudgkin_huxley_gating_variables.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# Steady-state gating variables and time constants
u_range = np.linspace(-60, 100, 1000)
v_range = u_range - 65.0

n_steady = alpha_n(u_range) / (alpha_n(u_range) + beta_n(u_range))
m_steady = alpha_m(u_range) / (alpha_m(u_range) + beta_m(u_range))
h_steady = alpha_h(u_range) / (alpha_h(u_range) + beta_h(u_range))

n_steady_time = 1 / (alpha_n(u_range) + beta_n(u_range))
m_steady_time = 1 / (alpha_m(u_range) + beta_m(u_range))
h_steady_time = 1 / (alpha_h(u_range) + beta_h(u_range))

# Steady-state gates
plt.figure(figsize=(10, 4))
plt.plot(v_range, n_steady, label="n∞")
plt.plot(v_range, m_steady, label="m∞")
plt.plot(v_range, h_steady, label="h∞")
plt.xlabel("Membrane potential (mV)")
plt.ylabel("Steady-state gating variable")
plt.title("Hodgkin-Huxley Steady-State Gates")
plt.legend()
plt.savefig(
    os.path.join(output_dir, "hudgkin_huxley_steady_gates.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# Steady-state time constants
plt.figure(figsize=(10, 4))
plt.plot(v_range, n_steady_time, label="τn")
plt.plot(v_range, m_steady_time, label="τm")
plt.plot(v_range, h_steady_time, label="τh")
plt.xlabel("Membrane potential (mV)")
plt.ylabel("Gating time constant (ms)")
plt.title("Hodgkin-Huxley Gating Time Constants")
plt.legend()
plt.savefig(
    os.path.join(output_dir, "hudgkin_huxley_time_constants.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.show()
