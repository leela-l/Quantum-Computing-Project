import numpy as np
from numpy.linalg import eigh
import matplotlib.pyplot as plt
from scipy import constants
#Initial code to solve 1D t-indep shcrodinger


def Delta(t):
    t_max = 10**(-6)
    delta_max = 2*np.pi*50*10**6 #used just pi for now as that is what worked for previous calcs
    return 8*delta_max*((t-t_max/2)/t_max)**3


def Omega(delta):
    return 2*np.pi * 1e6 + 0 * delta


def H(V, t, resid_plot):
    if resid_plot == True:
        delta = 0
    else:
        delta = Delta(t)
    omega = Omega(delta)
    H_matrix= 0.5*hbar * np.array([
        [2*delta,                   omega*np.exp(-1j*Phi_L),    omega*np.exp(-1j*Phi_L),      0                          ],
        [omega*np.exp(1j*Phi_L),    0,                          0,                            omega*np.exp(-1j*Phi_L)    ],
        [omega*np.exp(1j*Phi_L),    0,                          0,                            omega*np.exp(-1j*Phi_L)    ],
        [0,                         omega*np.exp(1j*Phi_L),     omega*np.exp(1j*Phi_L),       -2*delta + 2*V             ],
        ], dtype=complex)
    return H_matrix


def step(H_matrix, psi, dt):
    eigvals, R_dagger = eigh(H_matrix)
    D = np.diag(np.exp(-1j * eigvals * dt / hbar)) # diagonal matrix with
    R = R_dagger.conj().T #rows = conjugated eigenvectors
    return R_dagger @ D @ R @ psi


def evolve(times, V, resid_plot):
    psi = psi0.copy()
    states = [psi0]

    for i in range(len(times)-1):
        t_mid = times[i] + dt/2
        psi = step(H(V, t_mid, resid_plot), psi, dt)
        states.append(psi)

    return np.array(states)




def bell_fidelity(psi_t):
    return np.abs(psi_t @ bell_state.conj())**2



Omega0= 2*np.pi*10**6
Delta0 = 0
Phi_L = 1
hbar = constants.hbar

psi0 = np.array([1, 0, 0, 0], dtype=complex) #initial state in |00>
bell_state = np.array([0, 1, 1, 0], dtype=complex) / np.sqrt(2)   # (|01> + |10>)/sqrt2


V_max = 50*Omega0
V_values = np.linspace(0, V_max, 100)
v_step = V_max/100
print("v_step = ", v_step/np.pi)
#range of V's to show spread


#list of times to look at system (frames of animation)
steps = 200
times = np.linspace(0, 10**(-6), steps)

dt = times[1]-times[0]

# PLOT
fig, (ax_001, ax_002) = plt.subplots(2,1, figsize=(10,5), sharex=True, height_ratios=(3,1))
fig2, (ax_bell1, ax_bell2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, height_ratios=(3,1))

ax_d00 = ax_001.twinx()
ax_dbell = ax_bell1.twinx()

#evolve state for V = 0
psi_t = evolve(times, 0, False)
psi_V0 = psi_t.copy()

# store end of sweep results for each V (V = 0 first)
F_final   = [bell_fidelity(psi_t)[-1]]
P00_final = [np.abs(psi_t[-1, 0])**2]
P11_final = [np.abs(psi_t[-1, 3])**2]

#initial state plot for V = 0
ax_001.plot(times*1e6, np.abs(psi_t[:, 0])**2, color="c", lw = 2)
ax_bell1.plot(times*1e6, bell_fidelity(psi_t), color="c", lw = 2)

delta_vals = np.array([Delta(t) for t in times])
ax_d00.set_ylabel(r"$\Delta / 2\pi$ (MHz)",  fontsize = 14)
ax_d00.plot(times*1e6, delta_vals/(2*np.pi*10**6), color="grey", alpha=0.5, lw=1)
ax_dbell.set_ylabel(r"$\Delta / 2\pi$ (MHz)",  fontsize = 14)
ax_dbell.plot(times*1e6, delta_vals/(2*np.pi*10**6), color="grey", alpha=0.5, lw=1)

ax_d00.tick_params(axis="y", colors="grey")
ax_dbell.tick_params(axis="y", colors="grey")

for V in V_values[1:]:
    #evolve state for varying V
    psi_t = evolve(times, V, False)
    alpha = 0.05 + 0.95 * (V / V_max) #colour gets darker for larger V
    ax_001.plot(times*1e6, np.abs(psi_t[:, 0])**2, color="mediumvioletred", alpha = alpha, lw=1)
    ax_bell1.plot(times*1e6, bell_fidelity(psi_t), color="mediumvioletred", alpha = alpha, lw=1)
    
    F_final.append(bell_fidelity(psi_t)[-1])
    P00_final.append(np.abs(psi_t[-1, 0])**2)
    P11_final.append(np.abs(psi_t[-1, 3])**2)

#convert to np arrays
F_final, P00_final, P11_final = map(np.array, (F_final, P00_final, P11_final))

ax_001.set_xlim(0, 1)
ax_001.set_ylim(0, 1)
ax_bell1.set_xlim(0, 1)
ax_bell1.set_ylim(0, 1)
ax_d00.set_xlim(0, 1)
ax_d00.set_ylim(-50, 50)
ax_dbell.set_xlim(0, 1)
ax_dbell.set_ylim(-50, 50)

ax_001.set_ylabel(r"$P_{|00\rangle}$", fontsize = 14)
ax_bell1.set_ylabel(r"$P_{|\psi^+\rangle}$",  fontsize = 14)


P00_tindep_analytic = np.load("P00_tindep_an.npy")

Pbell_tindep_analytic = np.load("Pbell_tindep_an.npy")


psi_static = evolve(times, 0, True)
P00_td   = np.abs(psi_static[:, 0])**2
Pbell_td = bell_fidelity(psi_static)



resid_P00   = P00_td   - P00_tindep_analytic
resid_Pbell = Pbell_td - Pbell_tindep_analytic

frac_res00 = resid_P00/ np.sqrt(np.mean(P00_tindep_analytic**2))
frac_resbell = resid_Pbell/ np.sqrt(np.mean(Pbell_tindep_analytic**2))

print("max |resid| P00   =", np.abs(resid_P00).max())
print("max |resid| Pbell =", np.abs(resid_Pbell).max())


ax_002.scatter(times*1e6, frac_res00, color="c", s = 2)
ax_002.axhline(0, color="k", lw=0.5)
ax_002.set_ylabel("Fractional\nResidual",  fontsize = 14)

ax_bell2.scatter(times*1e6, frac_resbell, color="mediumvioletred", s = 2)
ax_bell2.axhline(0, color="k", lw=0.5)
ax_bell2.set_ylabel("Fractional\nResidual",  fontsize = 14)
ax_bell2.set_xlabel("Time (µs)",  fontsize = 14)


ax_bell2.tick_params(axis='both', which='major', labelsize=14)
ax_bell1.tick_params(axis='both', which='major', labelsize=14)
ax_dbell.tick_params(axis='both', which='major', labelsize=14)
ax_002.tick_params(axis='both', which='major', labelsize=14)
ax_001.tick_params(axis='both', which='major', labelsize=14)
ax_d00.tick_params(axis='both', which='major', labelsize=14)

ax_bell2.spines["top"].set_visible(False)
ax_bell2.spines["right"].set_visible(False)
ax_bell1.spines["top"].set_visible(False)
ax_bell1.spines["right"].set_visible(False)
ax_dbell.spines["top"].set_visible(False)
ax_dbell.spines["left"].set_visible(False)

ax_002.spines["top"].set_visible(False)
ax_002.spines["right"].set_visible(False)
ax_001.spines["top"].set_visible(False)
ax_001.spines["right"].set_visible(False)
ax_d00.spines["top"].set_visible(False)
ax_d00.spines["left"].set_visible(False)

fig2.tight_layout()


psi_Vmax = psi_t

P00_V0,   Pb_V0   = np.abs(psi_V0[:, 0])**2,   bell_fidelity(psi_V0)
P00_Vmax, Pb_Vmax = np.abs(psi_Vmax[:, 0])**2, bell_fidelity(psi_Vmax)

def first_time(mask):
    """First time (in us) where the condition is true, else nan."""
    return times[np.argmax(mask)]*1e6 if mask.any() else np.nan

# onset: first time P00 drops below 0.99, or Pbell rises above 0.01
print("P00 onset (V=0):    ", first_time(P00_V0   < 0.99), "us")
print("P00 onset (V=Vmax): ", first_time(P00_Vmax < 0.99), "us")
print("Bell onset (V=0):   ", first_time(Pb_V0    > 0.01), "us")
print("Bell onset (V=Vmax):", first_time(Pb_Vmax  > 0.01), "us")

# predicted time when |Delta| = sqrt(2)*Omega (Delta = 400*Omega*x^3, x = (t-0.5us)/1us)
x = (np.sqrt(2)/400)**(1/3)
print("Predicted entry to |Delta| = sqrt2*Omega:", (0.5 - x)*1, "us")   # about 0.348 us

# final values at t = 1 us
print(f"Final P00:  V=0 -> {P00_V0[-1]:.4f},  V=50Omega -> {P00_Vmax[-1]:.4f}")
print(f"Final Pbell: V=0 -> {Pb_V0[-1]:.4f},  V=50Omega -> {Pb_Vmax[-1]:.4f}")
print(f"Final P11 at V=50Omega: {np.abs(psi_Vmax[-1,3])**2:.4f}")
print(f"Min P00 over sweep: V=0 -> {P00_V0.min():.4f}, V=50Omega -> {P00_Vmax.min():.4f}")


plt.show()