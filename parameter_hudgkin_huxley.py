E_K = -12.0 # mV
E_NA = 120.0 # mV
E_L = 10.613 # mV
G_MAX_NA = 120.0 # mS/cm^2
G_MAX_K = 36.0 # mS/cm^2
G_L = 0.3 # mS/cm^2
C = 1.0 # miuF/cm^2
INPUT = 2.0 # miuA/cm^2
TOTAL_TIME = 100 # total time ms
DT = 0.001 # mS
RANGE_T = int(TOTAL_TIME / DT) # the number of steps in Euler's method
U_INIT = 0.0 # mV, u = V_m + 65
N_INIT = 0.0 # dimensionless probabilities
M_INIT = 0.0
H_INIT = 0.0

