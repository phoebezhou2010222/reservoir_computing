import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import os

def lif_neuron(n_neurons=1000, n_record=10, dt=0.1, total_time=1000.0,
               v_init=-75.0, v_th=-55.0, v_reset=-75.0,
               tau_m=10.0, g_l=10.0, e_l=-75.0, t_ref=2.0,
               input_strength=500.0, input_start_step=0, input_end_step=500):
    # standard LIF with a refractory period and constant input
    
    # Number of time steps
    n_steps = int(total_time/dt) + 1

    # Time
    time = np.arange(n_steps) * dt

    # Voltage, n_neurons dimensional vector, all entries initialized to v_init
    v = np.full(n_neurons, v_init, dtype = float)

    # Track ref_steps for each neuron
    refractory = np.zeros(n_neurons, dtype = int)

    #Only plot the first n_record or less neurons
    traces = np.zeros((min(n_record, n_neurons), n_steps))

    # Save spike times of all neurons
    spike_times = []

    for t in range(n_steps - 1):
        traces[:, t] = v[:min(n_record, n_neurons)]

        current = input_strength if input_start_step <= t < input_end_step else 0.0

        # check and update neurons in refractory period
        v_next = v.copy()
        resting = refractory >0
        v_next[resting] = v_reset
        refractory[resting] -= 1

        # apply voltage update to those not in refractory period
        active = ~resting
        dv = (-(v[active] - e_l) + current / g_l) * (dt / tau_m)
        v_next[active] = v[active] + dv

        # check who spiked. Spiked is a boolean mask.
        spiked = active & (v_next >= v_th)
        for idx in np.flatnonzero(spiked):
            spike_times.append((idx+1, time[t+1]))
        v_next[spiked] = v_reset
        refractory[spiked] = round(t_ref / dt)
        v = v_next

    traces[:, -1] = v[:min(n_record, n_neurons)]
    return time, traces, spike_times, v_th

def lif_constant_neuron(n_neurons=1000, n_record = 10, dt=1.0, total_time=1000.0,
                        v_init=-60.0, v_peak=-40.0, v_reset=-60.0,
                        tau_m=10.0, i_norm=-39.99):
    n_steps = int(total_time/dt) + 1

    # time
    time = np.arange(n_steps) * dt # in ms

    # voltage
    v = np.full(n_neurons, v_init, dtype = float)

    #Only plot the first n_record or less neurons
    traces = np.zeros((min(n_record, n_neurons), n_steps))

    # record spike times
    spike_times = []

    for t in range(n_steps - 1):
        traces[:, t] = v[:min(n_record, n_neurons)]

        # update voltage
        v_next = v + (i_norm - v) * (dt / tau_m)

        # check neurons that spiked
        spiked = v_next >= v_peak
        for idx in np.flatnonzero(spiked):
            spike_times.append((idx + 1, time[t+1]))
        v_next[spiked] = v_reset

        v = v_next

    traces[:, -1] = v[:min(n_record, n_neurons)]
    return time, traces, spike_times, v_peak

# Normalized LIF, oscillating equilibrium input
def lif_oscillating_neuron(n_neurons = 1000, n_record = 10, dt=1.0, total_time=1000,
                           v_init=-60.0, v_peak=-40.0, v_reset=-60.0,
                           tau_m=10.0, i_base=-40.0, amplitude=10.0, 
                           frequency=0.08): # cycles per millisecond (8Hz)
    n_steps = int(total_time / dt) + 1

    # time
    time = np.arange(n_steps) * dt

    # define normalized oscillatory input current (a 1D array with size same as time)
    equilibrium_voltage = i_base + amplitude * np.cos(2 * np.pi * frequency * time)

    # voltage
    v = np.full(n_neurons, v_init)

    traces = np.zeros((min(n_record, n_neurons), n_steps))
    spike_times = []

    for t in range(n_steps - 1):
        traces[:, t] = v[:min(n_record, n_neurons)]

        # Update voltage
        v_next = v + (equilibrium_voltage[t] - v) * (dt / tau_m)

        # Check spikes
        spiked = v_next >= v_peak
        for idx in np.flatnonzero(spiked):
            spike_times.append((idx + 1, time[t+1]))
        v_next[spiked] = v_reset

        v = v_next

    traces[:, -1] = v[:min(n_record, n_neurons)]
    return time, traces, spike_times, v_peak


# Hodgkin-Huxley gating rates
def beta_n(u):
    return 0.125 * np.exp(-u / 80.0)

def alpha_n(u):
    return np.where(
        np.abs(u - 10.0) < 1e-8,
        0.1,
        0.01 * (10.0 - u) /
        np.expm1((10.0 - u) / 10.0)
    )

def alpha_m(u):
    return np.where(
        np.abs(u - 25.0) < 1e-8,
        1.0,
        0.1 * (25.0 - u) /
        np.expm1((25.0 - u) / 10.0)
    )

def beta_m(u):
    return 4.0 * np.exp(-u / 18.0)

def alpha_h(u):
    return 0.07 * np.exp(-u / 20.0)

def beta_h(u):
    return 1.0 / (1.0 + np.exp((30.0 - u) / 10.0))

def hodgkin_huxley_neuron(n_neurons = 1000, n_record = 10, dt=0.01, total_time=100,
                          u_init = 0.0, n_init = 0.0, m_init=0.0, h_init=0.0,
                          input_current=2.0, e_k=-12.0, e_na=120.0,
                          e_l=10.613, g_max_na=120.0, g_max_k=36.0, g_l=0.3, 
                          c=1.0, spike_threshold=0.0):
    n_steps = int(total_time / dt) + 1

    # time
    time = np.arange(n_steps) * dt

    # initialize voltage, where u = v + 60.0
    u = np.full(n_neurons, u_init)

    # initialize gating conductances
    n = np.full(n_neurons, n_init)
    m = np.full(n_neurons, m_init)
    h = np.full(n_neurons, h_init)

    traces = np.zeros((min(n_record, n_neurons), n_steps))

    spike_times = []

    for t in range(n_steps - 1):
        traces[:, t] = u[:min(n_record, n_neurons)] - 65.0

        # ion currents
        i_na = g_max_na * m**3 * h * (u - e_na)
        i_k = g_max_k * n**4 * (u - e_k)
        i_l = g_l * (u - e_l)

        # delta voltage
        du_dt = (input_current - i_na - i_k - i_l) / c

        # delta gating rates
        dn_dt = alpha_n(u) * (1 - n) - beta_n(u) * n
        dm_dt = alpha_m(u) * (1 - m) - beta_m(u) * m
        dh_dt = alpha_h(u) * (1 - h) - beta_h(u) * h

        # update voltage and gating rates
        u_next = u + dt * du_dt
        n = n + dt * dn_dt
        m = m + dt * dm_dt
        h = h + dt * dh_dt

        # count the number of neurons that crossed the spike_threshold from below x-axis to above x-axis
        spiked = (u - 65.0 < spike_threshold) & (u_next - 65.0 >= spike_threshold)
        for idx in np.flatnonzero(spiked):
            spike_times.append((idx + 1, time[t + 1]))

        u = u_next

    traces[:, -1] = u[:min(n_record, n_neurons)] - 65.0
    return time, traces, spike_times, spike_threshold

# Morris-Lecar, Class I
def morris_lecar_neuron(n_neurons=1000, n_record=10, dt=0.05, total_time=1500,
                        v_init=-60.0, input_current=45.0, c=20.0, phi=0.067,
                        g_ca=4.0, g_k=8.0, g_l=2.0, e_ca=120.0, 
                        e_k=-84.0, e_l=-60.0, v1=-1.2, v2=18.0,
                        v3=12.0, v4=17.4, spike_threshold=0.0):
    n_steps = int(total_time / dt) + 1

    # time
    time = np.arange(n_steps) * dt

    # voltage
    v = np.full(n_neurons, v_init, dtype = float)

    n = np.full(n_neurons, 0.5 * (1 + np.tanh((v_init - v3) / v4)))

    traces = np.zeros((min(n_record, n_neurons), n_steps))

    spike_times = []

    for t in range(n_steps - 1):
        traces[:, t] = v[:min(n_record, n_neurons)]

        m_steady = 0.5 * (1 + np.tanh((v - v1) / v2))
        n_steady = 0.5 * (1 + np.tanh((v - v3) / v4))
        n_time_constant = 1 / np.cosh((v - v3) / (2 * v4))

        i_ca = g_ca * m_steady * (v - e_ca)
        i_k = g_k * n * (v - e_k)
        i_l = g_l * (v - e_l)
        dv_dt = (input_current - i_ca - i_k - i_l) / c
        dn_dt = phi * (n_steady - n) / n_time_constant

        v_next = v + dt * dv_dt
        n = n + dt * dn_dt

        # Morris-Lecar has no reset: count the amount of neurons that cross 0.0mV from below to above x-axis
        spiked = (v < spike_threshold) & (v_next >= spike_threshold)
        for idx in np.flatnonzero(spiked):
            spike_times.append((idx + 1, time[t + 1]))

        v = v_next

    traces[:, -1] = v[:min(n_record, n_neurons)]
    return time, traces, spike_times, spike_threshold

if __name__ == "__main__":
    N_NEURONS = 100
    model = "lif_oscillating" 

    if model == "lif":
        time, traces, spike_times, threshold = lif_neuron(n_neurons = N_NEURONS)
    elif model == "lif_constant":
        time, traces, spike_times, threshold = lif_constant_neuron(n_neurons = N_NEURONS)
    elif model == "lif_oscillating":
        rng = np.random.default_rng()
        v_initial = rng.uniform(low=-60.0, high=-40.0, size = N_NEURONS)
        n_neurons = N_NEURONS
        n_record = 10
        dt=0.1 # reach a point where solution is visully similar
        total_time = 1000
        v_peak=-40.0
        v_reset=-60.0
        time, traces, spike_times, threshold = lif_oscillating_neuron(n_neurons, n_record, dt, total_time, 
                                                                      v_initial, v_peak, v_reset,
                                                                      tau_m=10.0, i_base=-40.0, amplitude=10.0, 
                                                                      frequency=0.08) # cycles per millisecond (8Hz)
    elif model == "hh":
        time, traces, spike_times, threshold = hodgkin_huxley_neuron(n_neurons = N_NEURONS)
    elif model == "ml":
        time, traces, spike_times, threshold = morris_lecar_neuron(n_neurons = N_NEURONS)
    else:
        raise ValueError("No model selected.")

    output_dir = os.path.join("outputs", "vectorized_models", model)
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, f"spike_times_{N_NEURONS}.csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["neuron", "time_ms"])
        writer.writerows(spike_times)

    n_plot = traces.shape[0]

    plt.figure(figsize=(12, 4 * n_plot))

    for i in range(n_plot):
        plt.plot(time / 1000, traces[i])

        # cosmetic spikes
        if model in ["lif", "lif_constant", "lif_oscillating"]:
            plt.axhline(threshold, linestyle="--", label="Threshold")
            for neuron, spike_time in spike_times:
                if neuron == i + 1:
                    plt.vlines(spike_time / 1000, threshold, -10.0)

        plt.ylabel(f"Neuron {i + 1}\n(mV)")
        plt.xlabel("Time (s)")

    plt.suptitle(f"{model}: First {n_plot} Neurons", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    plt.savefig(
        os.path.join(output_dir, f"voltage_{N_NEURONS}.png"),
        dpi=150,
        bbox_inches="tight"
    )

   