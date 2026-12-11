# Lecture V, slides 49-53
# QIF: dv/dt = v^2 + I
# Tsodyks-Markram between spikes with jump rules for u, x, and s

import os
import csv
import numpy as np
import matplotlib.pyplot as plt

def simulate_stp(dt, total_time, current, tau_d, tau_f, tau_s, U, A, 
                 v_init, v_peak, v_reset):
    n_steps = round(total_time/dt) + 1
    time = np.arange(n_steps) * dt
    v = np.full(n_steps, v_init)
    u = np.full(n_steps, 0.0)
    x = np.full(n_steps, 1.0)
    s = np.full(n_steps, 0.0)

    spikes = []
    amplitudes = []

    for t in range(n_steps):
        if t == n_steps - 1:
            break

        v_next = v[t] + dt * (v[t] * v[t] + current)
        u_next = u[t] + dt * (-u[t] / tau_f)
        x_next = x[t] + dt * ((1.0-x[t]) / tau_d)
        s_next = s[t] + dt * (-s[t] / tau_s)

        if v_next >= v_peak:
            u_next += + U * (1.0 - u_next)
            release = u_next * x_next
            x_next *= (1.0 - u_next)
            s_next += A * release
            spikes.append(time[t+1])
            amplitudes.append(A * release)
            v_next = v_reset

        v[t+1] = v_next
        u[t+1] = u_next
        x[t+1] = x_next
        s[t+1] = s_next

    return time, v, u, x, s, np.asarray(spikes), np.asarray(amplitudes)
            
if __name__ == "__main__":
    dt = 0.0001  # seconds
    total_time = 500.0  # seconds
    current = 0.01
    tau_s = 20.0
    A = 1.0
    experiments = [
        ('slide52_depression', 750.0, 50.0, 0.5),
        ('slide53_facilitation', 50.0, 750.0, 0.15),
    ]
    v_init = -10.0
    v_peak = 50.0
    v_reset = -10.0
    for name, tau_d, tau_f, U in experiments:
        time, v, u, x, s, spikes, amplitudes = simulate_stp(
            dt, total_time, current, tau_d, tau_f, tau_s, U, A, v_init, v_peak, v_reset)
        folder = os.path.join('outputs', 'lecture5_reproductions', 'stp', name)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, 'spike_times_and_release.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['time_s', 'release_increment'])
            writer.writerows(zip(spikes, amplitudes))

        t, v, u, x, s = time, v, u, x, s
        plt.figure(figsize=(11, 10))
        plt.subplot(4, 1, 1)
        plt.plot(t, v, linewidth=0.7)
        for spike in spikes:
            plt.vlines(spike, 0, 50, linewidth=0.6)  # cosmetic spikes after reset
        plt.ylabel('QIF voltage')
        plt.subplot(4, 1, 2)
        plt.plot(t, u, label='u: utilization')
        plt.plot(t, x, label='x: resources')
        plt.ylabel('STP states')
        plt.legend()
        plt.subplot(4, 1, 3)
        plt.plot(t, s)
        plt.ylabel('s: synaptic output')
        plt.subplot(4, 1, 4)
        plt.plot(spikes, amplitudes, marker='o', linewidth=1)
        plt.ylabel('Release per spike')
        plt.xlabel('Time (seconds)')
        plt.suptitle(name)
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(os.path.join(folder, 'four_panels.png'), dpi=150)
        plt.close()