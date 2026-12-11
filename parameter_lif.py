V_TH = -55.0 # spike threshold
V_RESET = -75.0 # voltage after a spike
V_INIT = -75.0 # starting voltage
TAU_M = 10.0 # membrane time constant
G_L = 10.0 # leak conductance
C = TAU_M * G_L # membrane capacitance
E_L = -75.0 # resting/leak reversal potential
DT = 0.1 # time step ms
TREF = 2.0 # refractory period, in ms
TOTAL_TIME = 1000 # total time ms
RANGE_T = int(TOTAL_TIME / DT) # the number of steps in Euler's method

# INPUT
INPUT_START_STEP = 0
INPUT_END_STEP = 500
INPUT_STRENGTH = 500 # constant amount of current while the input is on

# PARAMETERS FOR LIF WITH NORMALIZED EQUILIBRIUM VOLTAGE
V_INIT_NORM = -60.0 # mV
I_NORM = -39.99 # pA
V_PEAK_NORM = -40.0 # mV
V_RESET_NORM = -60.0 # mV
TAU_M_NORM = 10.0 # ms
TOTAL_TIME_NORM = 1000 # total time ms
DT_NORM = 1.0 # time step ms
RANGE_T_NORM = int(TOTAL_TIME_NORM/DT_NORM) # the number of steps in Euler's method

# For time-varying inputs
I_BASE_NORM = -40.0 # mV
AMPLITUDE_NORM = 10.0 # mV
FREQUENCY_NORM = 0.008 # cycle/ms
