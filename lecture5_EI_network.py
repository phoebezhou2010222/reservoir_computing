"""
Lecture V, slides 8-12: excitatory/inhibitory Morris-Lecar network.
"""

import csv
import os
import numpy as np
import matplotlib.pyplot as plt


def morris_lecar_derivatives(y, input_current, omegaee, omegaei, omegaie, omegaii, 
                             p, syn, NE, NI): 
    ve = y[:NE]
    ne = y[NE:2*NE]
    se = y[2*NE:3*NE]
    vi = y[3*NE:3*NE + NI]
    ni = y[3*NE+NI:3*NE + 2*NI]
    si = y[3*NE+2*NI:3*NE + 3*NI]

    me_steady = 0.5 * (1 + np.tanh((ve - p["v1"]) / p["v2"]))
    ne_steady = 0.5 * (1 + np.tanh((ve - p["v3"]) / p["v4"]))
    tau_ne = 1 / np.cosh((ve - p["v3"]) / (2 * p["v4"]))
    
    mi_steady = 0.5 * (1 + np.tanh((vi - p["v1"]) / p["v2"]))
    ni_steady = 0.5 * (1 + np.tanh((vi - p["v3"]) / p["v4"]))
    tau_ni = 1 / np.cosh((vi - p["v3"]) / (2 * p["v4"]))

    i_ca_e = p["g_ca"] * me_steady * (ve - p["e_ca"])
    i_k_e = p["g_k"] * ne * (ve - p["e_k"])
    i_l_e = p["g_l"] * (ve - p["e_l"])

    i_ca_i = p["g_ca"] * mi_steady * (vi - p["e_ca"])
    i_k_i = p["g_k"] * ni * (vi - p["e_k"])
    i_l_i = p["g_l"] * (vi - p["e_l"])

    # postsynaptic AMPA current
    transmitter_e = syn["t_max"] / (1 + np.exp(-(ve - syn["v_t"]) / syn["k_p"]))
    transmitter_i = syn["t_max"] / (1 + np.exp(-(vi - syn["v_t"]) / syn["k_p"]))
    i_syn_e = syn["gbar_e"] * (omegaee @ se) * (ve - syn["e_ampa"]) + syn["gbar_i"] * (omegaei @ si) * (ve - syn["e_gaba"])
    i_syn_i = syn["gbar_i"] * (omegaii @ si) * (vi - syn["e_gaba"]) + syn["gbar_e"] * (omegaie @ se) * (vi - syn["e_ampa"])

    # derivatives: all evaluted from the same state y
    ie = input_current[:NE]
    ii = input_current[NE:]

    dve_dt = (ie - i_ca_e - i_k_e - i_l_e - i_syn_e) / p["c"]
    dne_dt = p["phi"] * (ne_steady - ne) / tau_ne
    dse_dt = syn["a_r_e"] * transmitter_e * (1-se) - syn["a_d_e"] * se

    dvi_dt = (ii - i_ca_i - i_k_i - i_l_i - i_syn_i) / p["c"]
    dni_dt = p["phi"] * (ni_steady - ni) / tau_ni
    dsi_dt = syn["a_r_i"] * transmitter_i * (1-si) - syn["a_d_i"] * si

    return np.concatenate((dve_dt, dne_dt, dse_dt, dvi_dt, dni_dt, dsi_dt))

def simulate_network(NE, NI, dt, total_time, n_record, v_init, n_init, s_init, 
                     input_current, omegaee, omegaei, omegaie, omegaii, p, syn, 
                     spike_threshold = 0.0):
    
    N = NE + NI
    y = np.concatenate((v_init[:NE], n_init[:NE], s_init[:NE],
                       v_init[NE:], n_init[NE:], s_init[NE:]))
    n_steps = round(total_time / dt) + 1
    time = np.arange(n_steps) * dt
    n_save_e = min(n_record, NE)
    n_save_i = min(n_record, NI)
    traces_e = np.zeros((n_save_e, n_steps))
    traces_i = np.zeros((n_save_i, n_steps))
    spike_times = []

    for t in range(n_steps):
        ve = y[:NE]
        vi = y[3*NE:3*NE + NI]
        traces_e[:, t] = ve[:n_save_e]
        traces_i[:, t] = vi[:n_save_i]

        if t == n_steps - 1:
            break

        dy = morris_lecar_derivatives(y, input_current, omegaee, omegaei, omegaie, omegaii, p, syn, NE, NI)

        y_next = y + dt * dy
        ve_next = y_next[:NE]
        vi_next = y_next[3*NE:3*NE + NI]
        for j in np.flatnonzero((ve < spike_threshold) & (ve_next >= spike_threshold)):
            spike_times.append((int(j+1), float(time[t+1]), "E"))
        for j in np.flatnonzero((vi < spike_threshold) & (vi_next >= spike_threshold)):
            spike_times.append((int(NE+j+1), float(time[t+1]), "I"))
        y = y_next

    return time, traces_e, traces_i, spike_times

def save_results(folder, name, NE, NI, time, traces_e, traces_i, spike_times):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, 'spike_times.csv'), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['neuron', 'time_ms', 'population'])
        writer.writerows(spike_times)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for j, trace in enumerate(traces_e):
        axes[0].plot(time/1000, trace, label=f'E {j+1}', linewidth=0.9)
    for j, trace in enumerate(traces_i):
        axes[1].plot(time/1000, trace, label=f'I {j+1}', linewidth=0.9)
    axes[0].set_ylabel('Excitatory V (mV)')
    axes[1].set_ylabel('Inhibitory V (mV)')
    axes[1].set_xlabel('Time (s)')
    if len(traces_e) <= 10: axes[0].legend(loc='upper right', fontsize=7, ncol=2)
    if len(traces_i) <= 10: axes[1].legend(loc='upper right', fontsize=7, ncol=2)
    fig.suptitle(f'Lecture V E/I network: {name} ({NE} E, {NI} I)')
    fig.tight_layout()
    fig.savefig(os.path.join(folder, 'voltage.png'), dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    NE = 10
    NI = 10
    N = NE + NI
    n_record = 10
    dt = 0.01 # ms
    total_time = 500.0 # ms
    firing_class = "II"
    spike_threshold = 0.0 # mV

    # Morris-Lecar Class II parameters
    p = {
        "c": 20.0,
        "phi": 0.04 if firing_class == "II" else 0.067,
        "g_ca": 4.4 if firing_class == "II" else 4.0, 
        "g_k": 8.0,
        "g_l": 2.0,
        "e_ca": 120.0,
        "e_k": -84.0,
        "e_l": -60.0,
        "v1": -1.2,
        "v2": 18.0,
        "v3": 2.0 if firing_class == "II" else 12.0,
        "v4": 30.0 if firing_class == "II" else 17.4,
    }

    # AMPA synapse parameters 
    syn = {
        "gbar_e": 1.0, # max conductance per connection
        "gbar_i": 1.0,
        "e_ampa": 0.0,
        "e_gaba": -75.0,
        "a_r_e": 1.1,
        "a_d_e": 0.19,
        "a_r_i": 5.0,
        "a_d_i": 0.18,
        "t_max": 1.0,
        "v_t": 2.0,
        "k_p": 5.0,
    }

    # Connectivity: omega[i, j] connects neuron j to neuron i (neuron j sends signals while neuron i receives it)
    # four binary connectivity matrixes
    rng = np.random.default_rng(1)
    connection_probability = 0.5
    omegaee = (rng.random((NE, NE)) < connection_probability).astype(float)
    omegaei = (rng.random((NE, NI)) < connection_probability).astype(float)
    omegaie = (rng.random((NI, NE)) < connection_probability).astype(float)
    omegaii = (rng.random((NI, NI)) < connection_probability).astype(float)
    np.fill_diagonal(omegaee, 0.0)
    np.fill_diagonal(omegaii, 0.0)

    v_init = rng.uniform(-60.0, -45.0, N)
    n_init = 0.5 * (1 + np.tanh((v_init - p["v3"]) / p["v4"]))
    s_init = np.zeros(N)

    reproductions = [("slide10_E90_I90", 90.0, 90.0),
                     ("slide11_E50_I90", 50.0, 90.0),
                     ("slide12_E90_I50", 90.0, 50.0)]

    for name, current_e, current_i in reproductions:
        input_current = np.concatenate((np.full(NE, current_e), np.full(NI, current_i)))
        time, traces_e, traces_i, spike_times = simulate_network(
            NE, NI, dt, total_time, n_record, v_init, n_init, s_init,
            input_current, omegaee, omegaei, omegaie, omegaii, p, syn, spike_threshold)
        folder = os.path.join('outputs', 'lecture5_reproductions', 'ei_network', name)
        save_results(folder, name, NE, NI, time, traces_e, traces_i, spike_times)
        print(f'{name}: {len(spike_times)} spikes; saved to {folder}')
