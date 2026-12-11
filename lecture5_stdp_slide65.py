# Lecture V, slide 65: stdp

import csv
import os
import numpy as np
import matplotlib.pyplot as plt

def simulate_stdp(dt, total_time, tau_r, tau_o, A_p, A_m, spike_step):
    n_steps = round(total_time/dt)
    w_store = []
    spike_pre = round(total_time * 0.5 / dt)

    for spike_post in range(1, n_steps, spike_step):
        w = 1.0
        o = 0.0
        r = 0.0

        for t in range(1, n_steps + 1):
            o = o + dt * (-o / tau_o)
            r = r + dt * (-r / tau_r)

            if t == spike_post:
                o = o + 1.0
                w = w + r * A_p

            if t == spike_pre:
                r = r + 1.0
                w = w + o * A_m

        delta_t = dt * spike_post - dt * spike_pre
        w_store.append((delta_t, w))

    return np.asarray(w_store)


if __name__ == "__main__":
    dt = 1e-5 # seconds
    total_time = 1 # second
    tau_r = 0.02 # presynaptic trace decay time
    tau_o = 0.02 # postsynaptic trace decay time
    A_p = 1.0 # potentiation amplitude
    A_m = -1.0 # depression amplitude
    spike_step = 100

    w_store = simulate_stdp(dt, total_time, tau_r, tau_o, A_p, A_m, spike_step)

    folder = os.path.join("outputs", "lecture5_reproductions", "stdp", "slide65")
    os.makedirs(folder, exist_ok=True)

    with open(os.path.join(folder, "stdp_window.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["delta_t_s", "final_weight"])
        writer.writerows(w_store)

    plt.figure(figsize=(9, 5))
    plt.plot(w_store[:, 0], w_store[:, 1], linewidth=1.5)
    plt.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    plt.xlabel("t_post - t_pre (s)")
    plt.ylabel("Final synaptic weight w")
    plt.title("Nicola Lecture V, slide 65: STDP")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "stdp_window.png"), dpi=150)
    plt.close()

