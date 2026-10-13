# lif.py

import numpy as np
import matplotlib.pyplot as plt
from parameter_lif import (
    V_TH, V_RESET, V_INIT,TAU_M, G_L, E_L, 
    DT, TREF, RANGE_T, INPUT_START_STEP, INPUT_END_STEP, 
    INPUT_STRENGTH)

import os

def lif_neuron():
    # Voltage
    v = np.zeros(RANGE_T)
    v[0] = V_INIT

    # Time
    time = np.arange(RANGE_T) * DT

    # Input Current
    input_current = np.zeros(RANGE_T)
    input_current[INPUT_START_STEP:INPUT_END_STEP] = INPUT_STRENGTH

    spike_times = []
    t_ref_steps = 0

    for t in range(RANGE_T - 1):
        if t_ref_steps > 0:
            v[t + 1] = V_RESET
            t_ref_steps -= 1
            continue

        dv = (-(v[t] - E_L) + input_current[t] / G_L) * (DT / TAU_M)
        v_next = v[t] + dv

        if v_next >= V_TH:
            spike_times.append(time[t + 1])
            v[t+1] = V_RESET
            t_ref_steps = round(TREF / DT)
        else:
            v[t+1] = v_next
    return time, v, spike_times

time, v, spike_times  = lif_neuron()

plt.plot(time, v)
plt.axhline(V_TH, linestyle="--", label="Threshold")
for i, spike_time in enumerate(spike_times):
    plt.axvline(
        spike_time,
        linestyle=":",
        label="Spike" if i == 0 else None
    )
plt.xlabel("Time (ms)")
plt.ylabel("Membrane potential(mV)")
plt.title("LIF Membrane Voltage")
plt.legend()

output_dir = "/Users/phoebezhou/Desktop/fading_memory/outputs"
os.makedirs(output_dir, exist_ok=True)
plt.savefig(
    os.path.join(output_dir, "lif_membrane_voltage.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

