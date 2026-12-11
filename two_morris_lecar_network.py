"""
Lecture IV: vectorized Morris-Lecar neurons with AMPA coupling.

"""

import csv
import os
import numpy as np
import matplotlib.pyplot as plt


def morris_lecar_derivatives(y, omega, input_current, p, syn):
    N = len(input_current)
    v = y[:N]
    n = y[N:2*N]
    s = y[2*N:3*N]

    m_steady = 0.5 * (1 + np.tanh((v - p["v1"]) / p["v2"]))
    n_steady = 0.5 * (1 + np.tanh((v - p["v3"]) / p["v4"]))
    tau_n = 1 / np.cosh((v - p["v3"]) / (2 * p["v4"]))

    i_ca = p["g_ca"] * m_steady * (v - p["e_ca"])
    i_k = p["g_k"] * n * (v - p["e_k"])
    i_l = p["g_l"] * (v - p["e_l"])

    # postsynaptic AMPA current
    transmitter = syn["t_max"] / (1 + np.exp(-(v - syn["v_t"]) / syn["k_p"]))
    i_syn = syn["gbar"] * (omega @ s) * (v - syn["e_ampa"])

    # derivatives: all evaluted from the same state y
    dv_dt = (input_current - i_ca - i_k - i_l - i_syn) / p["c"]
    dn_dt = p["phi"] * (n_steady - n) / tau_n
    ds_dt = syn["a_r"] * transmitter * (1-s) - syn["a_d"] * s

    return np.concatenate((dv_dt, dn_dt, ds_dt))

def simulate_network(N, dt, total_time, n_record, v_init, n_init, s_init, 
                     input_current, omega, p, syn, spike_threshold = 0.0):
    y = np.concatenate((v_init, n_init, s_init))
    n_steps = round(total_time / dt) + 1
    time = np.arange(n_steps) * dt

    n_save = min(n_record, N)
    traces = np.zeros((n_save, n_steps))
    i_syn_traces = np.zeros((n_save, n_steps))
    transmitter_saved = np.zeros((n_save, n_steps))
    activation_traces = np.zeros((n_save, n_steps))
    spike_times = []

    for t in range(n_steps):
        v = y[:N]
        s = y[2*N:3*N]

        traces[:, t] = v[:n_save]
        activation_traces[:, t] = s[:n_save]

        transmitter = syn["t_max"] / (
            1 + np.exp(-(v - syn["v_t"]) / syn["k_p"])
        )

        i_syn = syn["gbar"] * (omega @ s) * (v - syn["e_ampa"])

        transmitter_saved[:, t] = transmitter[:n_save]
        i_syn_traces[:, t] = i_syn[:n_save]

        if t == n_steps - 1:
            break

        dy = morris_lecar_derivatives(y, omega, input_current, p, syn)
        y_next = y + dt * dy

        spiked = (v < spike_threshold) & (y_next[:N] >= spike_threshold)

        for idx in np.flatnonzero(spiked):
            spike_times.append((idx + 1, time[t + 1]))

        y = y_next
    return time, traces, activation_traces, i_syn_traces, transmitter_saved, spike_times

if __name__ == "__main__":
    N = 2
    n_record = 10
    dt = 0.01 # ms
    total_time = 500.0 # ms
    firing_class = "II"
    spike_threshold = 0.0 # mV

    # Morris-Lecar Class II parameters
    p = {
        "c": np.full(N, 20.0),
        "phi": np.full(N, 0.04) if firing_class == "II" else np.full(N, 0.067),
        "g_ca": np.full(N, 4.4) if firing_class == "II" else np.full(N, 4.0), 
        "g_k": np.full(N, 8.0),
        "g_l": np.full(N, 2.0),
        "e_ca": np.full(N, 120.0),
        "e_k": np.full(N, -84.0),
        "e_l": np.full(N, -60.0),
        "v1": np.full(N, -1.2),
        "v2": np.full(N, 18.0),
        "v3": np.full(N, 2.0) if firing_class == "II" else np.full(N, 12.0),
        "v4": np.full(N, 30.0) if firing_class == "II" else np.full(N, 17.4),
    }

    # AMPA synapse parameters 
    syn = {
        "gbar": 1.0, # max conductance per connection
        "e_ampa": 0.0,
        "a_r": 1.1,
        "a_d": 0.19,
        "t_max": 1.0,
        "v_t": 2.0,
        "k_p": 5.0,
    }

    # Initial states: one value shared by all neurons, or N different values
    v_init = np.array([-55.0, -45.0]) #np.full(N, -60.0)
    s_init = np.full(N, 0.0)
    n_init = 0.5 * (1 + np.tanh((v_init - p["v3"]) / p["v4"]))
    input_current = np.full(N, 90.0) #np.array([60.0, 30.0]) 

    # Connectivity: omega[i, j] connects neuron j to neuron i (neuron j sends signals while neuron i receives it)
    omega = np.zeros((N, N))

    # Model name for N=2
    model_name = "none" # set none to have two independent neurons
    if model_name == "one_way":
        omega[1, 0] = 1.0
    elif model_name == "reciprocal":
        omega[1, 0] = 1.0
        omega[0, 1] = 1.0

    time, traces, activation_traces, i_syn_traces, transmitter_saved, spike_times = simulate_network(
        N, dt, total_time, n_record, v_init, n_init, s_init,
        input_current, omega, p, syn, spike_threshold)

    output_dir = os.path.join("outputs", "lecture4", firing_class, model_name, f"I1_{input_current[0]:g}_I2_{input_current[1]:g}")
    os.makedirs(output_dir, exist_ok = True)

    with open(os.path.join(output_dir, f"spike_times_{N}.csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["neuron", "time_ms"])
        writer.writerows(spike_times)

    n_plot = traces.shape[0]
    
    plt.figure(figsize=(12, 4 * n_plot))

    for i in range(n_plot):
        plt.subplot(n_plot, 1, i + 1)
        plt.plot(time / 1000, traces[i])
        plt.ylabel(f"Neuron {i + 1} (mV)")
        plt.xlabel("Time (s)")
    plt.suptitle(f"Morris-Lecar: {model_name}", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(output_dir, "voltage.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(12, 4 * n_plot))
    for i in range(n_plot):
        plt.subplot(n_plot, 1, i + 1)
        plt.plot(time / 1000, i_syn_traces[i])
        plt.ylabel(f"Neuron {i + 1}\nSynaptic current")
        plt.xlabel("Time (s)")

    plt.suptitle(f"Postsynaptic AMPA Current: {model_name}", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(output_dir, "postsynaptic_current.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(12, 4 * n_plot))
    for i in range(n_plot):
        plt.subplot(n_plot, 1, i + 1)
        plt.plot(time / 1000, transmitter_saved[i])
        plt.ylabel(f"Neuron {i + 1}\n[T] (mM)")
        plt.xlabel("Time (s)")

    plt.suptitle(f"Presynaptic Transmitter: {model_name}", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(output_dir, "transmitter.png"), dpi=150)
    plt.close()
    
    print(f"Simulated {N} neurons. Recorded {n_plot} traces and {len(spike_times)} spikes.")
    print(f"Outputs saved to {output_dir}")

    if N == 2:
        plt.figure(figsize=(12, 12))

        # Panel 1: Membrane voltage
        plt.subplot(4, 1, 1)
        for i in range(2):
            plt.plot(time / 1000, traces[i], label=f"Neuron {i + 1}")
        plt.ylabel("Voltage (mV)")
        plt.legend()

        # Panel 2: Synaptic activation
        plt.subplot(4, 1, 2)
        for i in range(2):
            plt.plot(time / 1000, activation_traces[i], label=f"Neuron {i + 1}")
        plt.ylabel("Synaptic activation")
        plt.legend()

        # Panel 3: Postsynaptic current
        plt.subplot(4, 1, 3)
        for i in range(2):
            plt.plot(time / 1000, i_syn_traces[i], label=f"Neuron {i + 1}")
        plt.ylabel("Synaptic current")
        plt.legend()

        # Panel 4: Transmitter concentration
        plt.subplot(4, 1, 4)
        for i in range(2):
            plt.plot(time / 1000, transmitter_saved[i], label=f"Neuron {i + 1}")
        plt.ylabel("[T] (mM)")
        plt.xlabel("Time (s)")
        plt.legend()

        plt.suptitle(f"Morris-Lecar: {model_name}", fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(os.path.join(output_dir, "combined.png"), dpi=150)
        plt.close()