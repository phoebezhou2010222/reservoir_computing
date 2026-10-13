# adex.py

import numpy as np
import matplotlib.pyplot as plt
from parameter_adex import (
    V_TH, V_RESET, V_INIT, E_L,
    TAU_M, G_L, C,
    V_T, DELTA_T,
    A, B, TAU_W, W_INIT,
    DT, RANGE_T,
    INPUT_START_STEP, INPUT_END_STEP, INPUT_STRENGTH
)

import os

def adex_neuron():
    # Voltage
    v = np.zeros(RANGE_T)
    v[0] = V_INIT

    # Adaptation
    w = np.zeros(RANGE_T)
    w[0] = W_INIT

    # Time
    time = np.arange(RANGE_T) * DT

    # Input Current
    input_current = np.zeros(RANGE_T)
    input_current[INPUT_START_STEP:INPUT_END_STEP] = INPUT_STRENGTH

    spike_times = []

    for t in range(RANGE_T - 1):

        # Update Voltage
        dv = (-G_L * (v[t] - E_L)
              + G_L * DELTA_T * np.exp((v[t] - V_T) / DELTA_T)
              - w[t]
              + input_current[t]) * (DT / C)
        v_next = v[t] + dv

        # Update adaptation current
        dw = (A * (v[t] - E_L) - w[t]) * (DT / TAU_W)
        w_next = w[t] + dw

        if v_next >= V_TH:
            spike_times.append(time[t + 1])
            v[t+1] = V_RESET
            w[t+1] = w_next + B
        else:
            v[t+1] = v_next
            w[t+1] = w_next
    return time, v, w, spike_times

time, v, w, spike_times  = adex_neuron()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

# Membrane voltage
ax1.plot(time, v)
ax1.axhline(V_TH, linestyle="--", label="Spike threshold")

for i, spike_time in enumerate(spike_times):
    ax1.axvline(
        spike_time,
        linestyle=":",
        label="Spike" if i == 0 else None
    )

ax1.set_ylabel("Membrane potential (mV)")
ax1.set_title("AdEx Membrane Voltage")
ax1.legend()

# Adaptation current
ax2.plot(time, w)
ax2.set_xlabel("Time (ms)")
ax2.set_ylabel("Adaptation current (pA)")
ax2.set_title("Adaptation Current")

plt.tight_layout()

output_dir = "/Users/phoebezhou/Desktop/fading_memory/outputs"
os.makedirs(output_dir, exist_ok=True)

plt.savefig(
    os.path.join(output_dir, "adex_voltage_adaptation.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
