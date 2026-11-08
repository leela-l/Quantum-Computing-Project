import numpy as np
from numpy.linalg import eigh
import matplotlib.pyplot as plt
from scipy import constants
#Initial code to solve 1D t-indep shcrodinger


def H(V):
    """Returns the H matrix given parameter V"""
    H_matrix= hbar * 0.5 * np.array([
        [2*Delta,                   Omega*np.exp(-1j*Phi_L),    Omega*np.exp(-1j*Phi_L),      0                          ],
        [Omega*np.exp(1j*Phi_L),    0,                          0,                            Omega*np.exp(-1j*Phi_L)    ],
        [Omega*np.exp(1j*Phi_L),    0,                          0,                            Omega*np.exp(-1j*Phi_L)    ],
        [0,                         Omega*np.exp(1j*Phi_L),     Omega*np.exp(1j*Phi_L),       -2*Delta + 2*V             ],
        ], dtype=complex)
    return H_matrix

    
def evolve(H_matrix, psi0, t):
    """Returns state vector at time t"""
    eigvals, R_dagger = eigh(H_matrix)
    #eigenvecs aka R_dagger is a 4x4 mat whose columns are the eigenvectors

    D = np.diag(np.exp(-1j * eigvals * t / hbar)) # diagonal matrix
    R = R_dagger.conj().T #rows = conjugated eigenvectors
    
    # See notes for why this convention taken
    return R_dagger @ D @ R @ psi0 #multiplying matrices according to eq 5.6


def bell_fidelity(psi):
    """Returns Bell Fildelity"""
    return np.abs(psi @ bell_state.conj())**2


#placeholder values for now (change to real vals)
hbar = constants.hbar
Omega = 2*np.pi*10**6
Delta = 0
Phi_L = 1

psi0 = np.array([1, 0, 0, 0], dtype=complex) #initial state in |00>
bell_state = np.array([0, 1, 1, 0], dtype=complex) / np.sqrt(2)   # (|01> + |10>)/sqrt2

V_max = Omega*50
V_values = np.linspace(0, V_max, 500)
#range of V's to show spread


#list of times to look at system (frames of animation)
steps = 200
times = np.linspace(0, 10**-6, steps)


# Plot P00
fig, (ax1_p00, ax2_p00, ax3_p00) = plt.subplots(3,1, figsize=(10,5), sharex=True, height_ratios=(3,1,1))

# Plot Bell
fig2, (ax1_pbell, ax2_pbell, ax3_pbell) = plt.subplots(3, 1, figsize=(10, 5), sharex=True, height_ratios=(3,1,1))


psi_t0 = np.array([evolve(H(0), psi0, t) for t in times])

# numerical results at V = 0, Delta = 0
P00_numeric = np.abs(psi_t0[:, 0])**2
Pbell_numeric = bell_fidelity(psi_t0)


ax1_p00.plot(times*1e6, P00_numeric, color="c", lw = 2)
ax1_pbell.plot(times*1e6, Pbell_numeric, color="c", lw = 2) 



#indexing for 1 till end of array bc first one should be blue (Fig 5.1)
for V in V_values[1:]:
    psi_t = np.array([evolve(H(V), psi0, t) for t in times])
    #Scale time axis *1e6
    #abs**2 is probability
    alpha = 0.05 + 0.95 * (V / V_max) #colour gets darker for larger V
    ax1_p00.plot(times*1e6, np.abs(psi_t[:, 0])**2, color="mediumvioletred", alpha = alpha, lw=1)
    ax1_pbell.plot(times*1e6, bell_fidelity(psi_t), color="mediumvioletred", alpha = alpha, lw=1)



ax1_p00.set_xlim(0, 1)
ax1_p00.set_ylim(0, 1)
ax1_pbell.set_xlim(0, 1)
ax1_pbell.set_ylim(0, 1)


ax1_p00.set_ylabel(r"$P_{|00\rangle}$")
ax1_pbell.set_ylabel(r"$P_{|\psi^+\rangle}$")

# analytic results at V = 0, Delta = 0
P00_analytic = (0.5 + 0.5*np.cos(Omega * times))**2
Pbell_analytic = 0.5 * np.sin(Omega * times)**2


# residuals
res00 = P00_numeric - P00_analytic
resbell = Pbell_numeric - Pbell_analytic

eps = 1e-3 * np.max(np.abs(P00_analytic))

# fractional residuals
frac_res00 = res00/ np.sqrt(np.mean(Pbell_analytic**2))
frac_resbell = resbell/ np.sqrt(np.mean(Pbell_analytic**2))

max_err = np.max(np.abs(res00))                    # worst-case absolute error
rms_err = np.sqrt(np.mean(res00**2))               # typical error
rel_L2  = np.linalg.norm(res00) / np.linalg.norm(P00_analytic) 

print(max_err)


ax2_p00.scatter(times * 1e6, res00, color="b", s = 2)
ax2_pbell.scatter(times * 1e6, resbell, color="g", s = 2)

ax2_pbell.set_ylabel(r"Residual $P_{|\psi^+\rangle}$")
ax2_p00.set_ylabel(r"Residual $P_{|00\rangle}$")



ax3_p00.scatter(times * 1e6, frac_res00, color="b", s = 2)
ax3_pbell.scatter(times * 1e6, frac_resbell, color="b", s = 2)

ax3_pbell.set_ylabel(r"Fractional residual $P_{|\psi^+\rangle}$")
ax3_p00.set_ylabel(r"Fractional residual $P_{|00\rangle}$")



ax3_p00.set_xlabel("Time (µs)")
ax3_pbell.set_xlabel("Time (µs)")


print("max abs(residual) (00):  ", np.max(np.abs(res00)))
print("max abs(residual) (Bell):", np.max(np.abs(resbell)))

print("max rms(residual) (00):  ", np.sqrt(np.mean(res00**2)))
print("max rms(residual) (Bell):", np.sqrt(np.mean(resbell**2)))

print("max relative err(residual) (00):  ", np.linalg.norm(res00) / np.linalg.norm(P00_analytic))
print("max relative err(residual) (Bell):", np.linalg.norm(resbell) / np.linalg.norm(Pbell_analytic))


plt.show()
