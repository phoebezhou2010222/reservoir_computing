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

def simulate_network(NE, NI, dt, total_time, n_record, 
                     v_init, n_init, s_init, 
                     baseline_current, eta, frequency_hz, 
                     omegaee, omegaei, omegaie, omegaii, 
                     p, syn, spike_threshold = 0.0):
    
    N = NE + NI
    y = np.concatenate((v_init[:NE], n_init[:NE], s_init[:NE],
                       v_init[NE:], n_init[NE:], s_init[NE:]))
    
    n_steps = round(total_time / dt) + 1
    time = np.arange(n_steps) * dt
    oscillator = np.cos(2 * np.pi * frequency_hz * time / 1000.0) # frequency_hz is in cycle per second
    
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

        input_current = baseline_current + eta * oscillator[t]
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

def save_results(folder, name, NE, NI, time, all_traces_e, all_traces_i, all_spike_times):
    os.makedirs(folder, exist_ok=True)
    n_runs = all_traces_e.shape[0]
    with open(os.path.join(folder, 'spike_times.csv'), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['run', 'neuron', 'time_ms', 'population'])
        for r in range(n_runs):
            for neuron, spike_time, population in all_spike_times[r]:
                writer.writerow([r+1, neuron, spike_time, population])

    populations = [("E", all_traces_e), ("I", all_traces_i)]
    for neuron_type, traces in populations:
        n_neurons = traces.shape[1]
        fig, axes = plt.subplots(n_neurons, 1, figsize = (12, 2.5*n_neurons), sharex=True)
        axes = np.atleast_1d(axes)
        for n in range(n_neurons):
            for r in range(n_runs):
                axes[n].plot(time / 1000, traces[r, n, :], label=f'Run{r+1}', linewidth=0.9, alpha=0.8)
            axes[n].set_title(f'{neuron_type}{n+1}')
            axes[n].set_ylabel('V (mV)')

        axes[0].legend()
        axes[-1].set_xlabel('Time (s)')

        axes[0].set_title(f'{name}: Population {neuron_type}\n{neuron_type}1')
        fig.tight_layout()

        fig.savefig(
            os.path.join(folder, f'voltage_{neuron_type}.png'),
            dpi=150
        )
        plt.close(fig)

def compute_summary_distance(all_traces_e, all_traces_i, time):

    all_traces = np.concatenate(
        (all_traces_e, all_traces_i), axis=1
    )

    # Only compare the final 100 ms
    late_traces = all_traces[:, :, time >= time[-1] - 100]

    n_runs = late_traces.shape[0]
    pair_distances = []

    for r1 in range(n_runs):
        for r2 in range(r1 + 1, n_runs):

            difference = np.abs(
                late_traces[r1] - late_traces[r2]
            )

            pair_distances.append(np.mean(difference))

    return np.mean(pair_distances)

def save_summary_heatmap(folder, name, summary_distances,
                         Q_values, frequency_values):

    os.makedirs(folder, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    im = ax.imshow(
        summary_distances,
        cmap='viridis',
        aspect='auto',
        origin='lower',
        vmin=0
    )

    ax.set_xticks(np.arange(len(Q_values)))
    ax.set_xticklabels(Q_values)

    ax.set_yticks(np.arange(len(frequency_values)))
    ax.set_yticklabels(frequency_values)

    ax.set_xlabel('Q')
    ax.set_ylabel('Frequency (Hz)')
    ax.set_title(f'{name}: Mean absolute voltage difference')

    fig.colorbar(im, ax=ax, label='Mean absolute difference (mV)')

    fig.tight_layout()

    fig.savefig(
        os.path.join(folder, f'{name}_summary_heatmap.png'),
        dpi=150
    )

    plt.close(fig)

if __name__ == "__main__":
    NE = 10
    NI = 10
    N = NE + NI

    n_record = 10
    n_runs = 2

    dt = 0.01 # ms
    total_time = 500.0 # ms

    current_e = 90.0
    current_i = 90.0

    firing_class = "II"
    spike_threshold = 0.0 # mV

    frequency_values = [2.0, 8.0, 20.0, 30.0, 40.0, 50.0] # 2.0, 8.0, 20.0, 30.0, 40.0, 50.0
    Q_values = [0.0, 25.0, 50.0, 75.0, 100.0, 125.0, 150.0, 175.0, 200.0, 225.0, 250.0, 275.0, 300.0, 325.0, 350.0, 400.0, 425.0, 450.0, 475.0, 500.0] # 0.0, 25.0, 50.0, 75.0, 100.0, 125.0, 150.0, 175.0, 200.0, 225.0, 250.0, 275.0, 300.0, 325.0, 350.0, 400.0, 425.0, 450.0, 475.0, 500.0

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

    # External input weights
    eta_base = rng.uniform(-1.0, 1.0, N)
    # should i use this or rng.uniform (-Q, Q, N)?

    init_rng = np.random.default_rng(3)
    v_initializations = init_rng.uniform(-60.0, -45.0, (n_runs, N))

    reproductions = [("slide10_E90_I90", 90.0, 90.0),
                     # ("slide11_E50_I90", 50.0, 90.0),
                     # ("slide12_E90_I50", 90.0, 50.0)
                     ]

    for name, current_e, current_i in reproductions:
        summary_distances = np.zeros((len(frequency_values), len(Q_values)))
        baseline_current = np.concatenate((
            np.full(NE, current_e),
            np.full(NI, current_i)
        ))

        for i, frequency_hz in enumerate(frequency_values):
            for j, Q in enumerate(Q_values):

                eta = Q * eta_base

                all_traces_e = []
                all_traces_i = []
                all_spike_times = []

                for r in range(n_runs):

                    v_init = v_initializations[r]

                    n_init = 0.5 * (
                        1 + np.tanh((v_init - p["v3"]) / p["v4"])
                    )

                    s_init = np.zeros(N)

                    time, traces_e, traces_i, spike_times = simulate_network(
                        NE, NI, dt, total_time, n_record,
                        v_init, n_init, s_init,
                        baseline_current, eta, frequency_hz,
                        omegaee, omegaei, omegaie, omegaii,
                        p, syn, spike_threshold
                    )

                    all_traces_e.append(traces_e)
                    all_traces_i.append(traces_i)
                    all_spike_times.append(spike_times)

                    print(f'Q={Q}, f={frequency_hz}, Run {r+1}: {len(spike_times)} spikes')

                all_traces_e = np.asarray(all_traces_e)
                all_traces_i = np.asarray(all_traces_i)

                # MAE for this condition
                distance = compute_summary_distance(all_traces_e, all_traces_i, time)
                summary_distances[i, j] = distance
                print(f'Mean absolute voltage difference: {distance:.3f} mV')

                condition_name = f'{name}_Q{Q:g}_f{frequency_hz:g}'

                folder = os.path.join(
                    'outputs', 'ei_network', condition_name
                )

                """
                save_results(
                    folder, condition_name, NE, NI, time,
                    all_traces_e, all_traces_i, all_spike_times
                )
                """

                print(f'Results saved to {folder}')
        
        parent_folder = os.path.join('outputs', 'ei_network')

        save_summary_heatmap(
            parent_folder, name, summary_distances,
            Q_values, frequency_values
        )