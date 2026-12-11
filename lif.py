# normalized LIF with time-varying input
import numpy as np
import math
import matplotlib.pyplot as plt
from parameter_lif import (
    I_NORM, V_INIT_NORM, V_PEAK_NORM, V_RESET_NORM, TAU_M_NORM,
    TOTAL_TIME_NORM, DT_NORM, RANGE_T_NORM,
    I_BASE_NORM, AMPLITUDE_NORM, FREQUENCY_NORM)

import os

def lif_neuron(): # not store every time step
    # Voltage
    v = np.zeros(RANGE_T_NORM) # redefine V into n x 1 vector, use matrix operations
    # update this, so that vectors are matrices
    # updating column at every time step
    v[0] = V_INIT_NORM # convert to an array
    # debugging: set n = 1, verify get the same output, set n = 1000 with all same neurons

    # Time
    time = np.arange(RANGE_T_NORM) * DT_NORM # in ms
    
    # Input
    equilibrium_voltage = (I_BASE_NORM + AMPLITUDE_NORM * np.cos(2 * np.pi * FREQUENCY_NORM * time))

    spike_times = []

    for t in range(RANGE_T_NORM - 1):
        v_next = v[t] + (equilibrium_voltage[t] - v[t]) * (DT_NORM / TAU_M_NORM)

        if v_next >= V_PEAK_NORM:
            spike_times.append(time[t + 1])
            v[t+1] = V_RESET_NORM
        else:
            v[t+1] = v_next
        
    return time, v, spike_times, equilibrium_voltage

time, v, spike_times, equilibrium_voltage  = lif_neuron()

plt.plot(time / 1000, v)
plt.axhline(V_PEAK_NORM, linestyle="--", label="Threshold")
for i, spike_time in enumerate(spike_times):
    plt.vlines(
        spike_time / 1000,
        V_PEAK_NORM,
        -10.0,
        label="Spike" if i == 0 else None
    )
plt.xlabel("Time (s)")
plt.ylabel("Membrane potential(mV)")
plt.title("LIF Membrane Voltage")
plt.legend()

output_dir = "/Users/phoebezhou/Desktop/fading_memory/outputs"
os.makedirs(output_dir, exist_ok=True)
plt.savefig(
    os.path.join(output_dir, "normalized_varying_input_lif_membrane_voltage.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.plot(time / 1000, equilibrium_voltage)
plt.xlabel("Time (s)")
plt.ylabel("Equilibrium Voltage (mV)")
plt.title("Time-Varying Equilibrium Voltage")
plt.legend()

output_dir = "/Users/phoebezhou/Desktop/fading_memory/outputs"
os.makedirs(output_dir, exist_ok=True)
plt.savefig(
    os.path.join(output_dir, "equilibrium_voltage.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


"""
# normalized LIF
import numpy as np
import matplotlib.pyplot as plt
from parameter_lif import (
    I_NORM, V_INIT_NORM, V_PEAK_NORM, V_RESET_NORM, TAU_M_NORM,
    TOTAL_TIME_NORM, DT_NORM, RANGE_T_NORM)

import os

def lif_neuron():
    # Voltage
    v = np.zeros(RANGE_T_NORM)
    v[0] = V_INIT_NORM

    # Time
    time = np.arange(RANGE_T_NORM) * DT_NORM # in ms

    spike_times = []

    for t in range(RANGE_T_NORM - 1):

        v_next = v[t] + (I_NORM - v[t]) * (DT_NORM / TAU_M_NORM)

        if v_next >= V_PEAK_NORM:
            spike_times.append(time[t + 1])
            v[t+1] = V_RESET_NORM
        else:
            v[t+1] = v_next
    return time, v, spike_times

time, v, spike_times  = lif_neuron()

plt.plot(time / 1000, v)
plt.axhline(V_PEAK_NORM, linestyle="--", label="Threshold")
for i, spike_time in enumerate(spike_times):
    plt.vlines(
        spike_time / 1000,
        V_PEAK_NORM,
        -10.0,
        label="Spike" if i == 0 else None
    )
plt.xlabel("Time (s)")
plt.ylabel("Membrane potential(mV)")
plt.title("LIF Membrane Voltage")
plt.legend()

output_dir = "/Users/phoebezhou/Desktop/fading_memory/outputs"
os.makedirs(output_dir, exist_ok=True)
plt.savefig(
    os.path.join(output_dir, "normalized_lif_membrane_voltage.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
"""

"""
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
"""