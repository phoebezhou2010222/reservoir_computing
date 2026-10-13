# Voltage / Membrane
V_RESET = -75.0 # voltage after a spike
V_INIT = -75.0 # starting voltage
E_L = -75.0 # resting/leak reversal potential

TAU_M = 10.0 # membrane time constant
G_L = 10.0 # leak conductance
C = TAU_M * G_L # membrane capacitance

# Exponential spike initiation
V_T = -55.0 # exponential spike-initiation voltage
DELTA_T = 2.0 # sharpness/steepness of spike initiation
V_TH = 20.0 # Spike threshold

# Adaptation
A = 2.0 # subthreshold adaptation strength
B = 20.0 # spike-triggered adaptation increment
TAU_W = 100.0 # adaptation time constant
W_INIT = 0.0 # starting adaptation current

# Simulation
DT = 0.1 # time step
TOTAL_TIME = 100 # ms
RANGE_T = int(TOTAL_TIME / DT) # the number of steps in Euler's method

# INPUT
INPUT_START_STEP = 0
INPUT_END_STEP = RANGE_T
INPUT_STRENGTH = 1000 # constant amount of current while the input is on