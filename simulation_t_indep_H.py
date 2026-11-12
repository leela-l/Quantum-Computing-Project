import numpy as np
from numpy.linalg import eigh
import matplotlib.pyplot as plt
from scipy import constants
from scipy.stats import gaussian_kde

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
v_step = V_max/500
print("v_step = ", v_step/np.pi)
#range of V's to show spread


#list of times to look at system (frames of animation)
steps = 200
times = np.linspace(0, 10**-6, steps)
t_step = 10**-6/steps
print("t step = ", t_step)

# Plot P00
fig, (ax1_p00, ax3_p00) = plt.subplots(2,1, figsize=(10,5), sharex=True, height_ratios=(3,1))

# Plot Bell
fig2, (ax1_pbell, ax3_pbell) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, height_ratios=(3,1))


psi_t0 = np.array([evolve(H(0), psi0, t) for t in times])

# numerical results at V = 0, Delta = 0
P00_numeric = np.abs(psi_t0[:, 0])**2
Pbell_numeric = bell_fidelity(psi_t0)
print("Max V = 0 fidelity: ", np.max(Pbell_numeric))


ax1_p00.plot(times*1e6, P00_numeric, color="c", lw = 2)
ax1_pbell.plot(times*1e6, Pbell_numeric, color="c", lw = 2) 
fidelities = []


#indexing for 1 till end of array bc first one should be blue (Fig 5.1)
for V in V_values[1:]:
    psi_t = np.array([evolve(H(V), psi0, t) for t in times])
    #Scale time axis *1e6
    #abs**2 is probability
    alpha = 0.05 + 0.95 * (V / V_max) #colour gets darker for larger V
    ax1_p00.plot(times*1e6, np.abs(psi_t[:, 0])**2, color="mediumvioletred", alpha = alpha, lw=1)
    ax1_pbell.plot(times*1e6, bell_fidelity(psi_t), color="mediumvioletred", alpha = alpha, lw=1)
    fidelities.append(np.max(bell_fidelity(psi_t)))
   
max_fidelity = np.max(fidelities)
print("Max fidelity: ", max_fidelity)
percen_error = (1- max_fidelity)*100
print("Percentage error: ", percen_error, "%")


# psi_t still holds the V = V_max evolution from the last loop pass
F_Vmax   = bell_fidelity(psi_t)
P00_Vmax = np.abs(psi_t[:, 0])**2

#argmax returns indicie of largest value
t_bell   = times[np.argmax(F_Vmax)]
mask     = times > 0.3e-6                  # skip the t=0 peak, find the return
t_return = times[mask][np.argmax(P00_Vmax[mask])]

# derived from setting t = pi/2 and pi respectively
t_bell_analytic   = np.pi / (np.sqrt(2) * Omega)      # 0.354 us
t_return_analytic = 2 * np.pi / (np.sqrt(2) * Omega)  # 0.707 us

print(f"Bell peak time:   {t_bell*1e6:.3f} us (ideal {t_bell_analytic*1e6:.3f} us)")
print(f"P00 return time:  {t_return*1e6:.3f} us (ideal {t_return_analytic*1e6:.3f} us)")
print(f"Return / Bell time: {t_return/t_bell:.3f} (theory 2)")
print(f"P00 speed-up vs V=0 (1 us period): {1e-6/t_return:.3f} (theory sqrt2 = {np.sqrt(2):.3f})")

# deviation from the ideal-blockade limit curves
print("max |Pbell - limit|:", np.max(np.abs(F_Vmax - np.sin(Omega*times/np.sqrt(2))**2)))
print("max |P00 - limit|:  ", np.max(np.abs(P00_Vmax - np.cos(Omega*times/np.sqrt(2))**2)))



ax1_p00.set_xlim(0, 1)
ax1_p00.set_ylim(0, 1)
ax1_pbell.set_xlim(0, 1)
ax1_pbell.set_ylim(0, 1)


ax1_p00.set_ylabel(r"$P_{|00\rangle}$", fontsize = 14)
ax1_pbell.set_ylabel(r"$P_{|\psi^+\rangle}$", fontsize = 14)

# analytic results at V = 0, Delta = 0
P00_analytic = (0.5 + 0.5*np.cos(Omega * times))**2
Pbell_analytic = 0.5 * np.sin(Omega * times)**2


# residuals
res00 = P00_numeric - P00_analytic
resbell = Pbell_numeric - Pbell_analytic

# fractional residuals
frac_res00 = res00/ np.sqrt(np.mean(P00_analytic**2))
frac_resbell = resbell/ np.sqrt(np.mean(Pbell_analytic**2))


ax3_p00.scatter(times * 1e6, frac_res00, color="b", s = 2)
ax3_pbell.scatter(times * 1e6, frac_resbell, color="b", s = 2)

ax3_pbell.set_ylabel("Fractional\nResidual", fontsize = 14)
ax3_p00.set_ylabel("Fractional\nResidual", fontsize = 14)

ax3_p00.axhline(0, color="k", linestyle=":", linewidth=1)
ax3_pbell.axhline(0, color="k", linestyle=":", linewidth=1)

ax1_p00.spines["top"].set_visible(False)
ax1_p00.spines["right"].set_visible(False)
ax1_pbell.spines["top"].set_visible(False)
ax1_pbell.spines["right"].set_visible(False)

ax1_pbell.tick_params(axis='both', which='major', labelsize=14)
ax3_pbell.tick_params(axis='both', which='major', labelsize=14)
ax1_p00.tick_params(axis='both', which='major', labelsize=14)
ax3_p00.tick_params(axis='both', which='major', labelsize=14)


ax3_p00.set_xlabel("Time (µs)",  fontsize = 14)
ax3_pbell.set_xlabel("Time (µs)", fontsize = 14)


print("max abs(residual) (00):  ", np.max(np.abs(res00)))
print("max abs(residual) (Bell):", np.max(np.abs(resbell)))

print("max rms(residual) (00):  ", np.sqrt(np.mean(res00**2)))
print("max rms(residual) (Bell):", np.sqrt(np.mean(resbell**2)))

print("max relative err(residual) (00):  ", np.linalg.norm(res00) / np.linalg.norm(P00_analytic))
print("max relative err(residual) (Bell): ", np.linalg.norm(resbell) / np.linalg.norm(Pbell_analytic))


plt.show()


np.save("P00_tindep_num.npy", P00_numeric)     
np.save("P00_tindep_an.npy", P00_analytic) 
np.save("Pbell_tindep_num.npy", Pbell_numeric)     
np.save("Pbell_tindep_an.npy", Pbell_analytic) 
