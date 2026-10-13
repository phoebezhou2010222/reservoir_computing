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