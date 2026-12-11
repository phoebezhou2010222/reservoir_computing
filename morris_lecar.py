
# Morris-Lecar Class I — Nicola Lecture III, slides 7–8
import numpy as np
import matplotlib.pyplot as plt
import os

# Class I parameters
C = 20.0
PHI = 0.067
G_CA = 4.0
G_K = 8.0
G_L = 2.0
E_CA = 120.0
E_K = -84.0
E_L = -60.0  # Nicola's slide prints +60; using -60
V1 = -1.2
V2 = 18.0
V3 = 12.0
V4 = 17.4

# Simulation parameters
INPUT = 45.0     # µA/cm²
DT = 0.05          # ms
TOTAL_TIME = 1500.0 # ms
RANGE_T = int(round(TOTAL_TIME / DT)) + 1

V_INIT = -60.0
N_INIT = 0.5 * (1 + np.tanh((V_INIT - V3) / V4))


# Steady-state functions
def m_steady(v):
    return 0.5 * (1 + np.tanh((v - V1) / V2))

def n_steady(v):
    return 0.5 * (1 + np.tanh((v - V3) / V4))

def n_time_constant(v):
    return 1 / np.cosh((v - V3) / (2 * V4))


def morris_lecar_neuron():
    # INITIALIZE STATES
    # Voltage
    v = np.zeros(RANGE_T)
    v[0] = V_INIT

    # Potassium activation
    n = np.zeros(RANGE_T)
    n[0] = N_INIT

    # Time
    time = np.arange(RANGE_T) * DT # in ms

    for t in range(RANGE_T - 1):
        # Ionic currents
        i_ca = G_CA * m_steady(v[t]) * (v[t] - E_CA)
        i_k = G_K * n[t] * (v[t] - E_K)
        i_l = G_L * (v[t] - E_L)

        # Update variables
        dv_dt = (INPUT - i_ca - i_k - i_l) / C
        dn_dt = PHI * (n_steady(v[t]) - n[t]) / n_time_constant(v[t])

        # Euler update
        v[t + 1] = v[t] + DT * dv_dt
        n[t + 1] = n[t] + DT * dn_dt

    return time, v, n


time, v, n = morris_lecar_neuron()

# Plot membrane voltage
plt.figure(figsize=(10, 4))
plt.plot(time, v)
plt.xlabel("Time (ms)")
plt.ylabel("Membrane potential (mV)")
plt.title("Morris-Lecar Class I Membrane Voltage")

output_dir = "/Users/phoebezhou/Desktop/fading_memory/outputs"
os.makedirs(output_dir, exist_ok=True)

plt.savefig(
    os.path.join(output_dir, "morris_lecar_class_I_voltage.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
