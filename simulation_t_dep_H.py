import numpy as np
from numpy.linalg import eigh
import matplotlib.pyplot as plt
from scipy import constants
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.cm import ScalarMappable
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

cols = ["#f7a8c8",   # pink
    "#ee5f6f",   # red
    "#f08a3c",   # orange
    "#f2c94c",   # yellow
    "#5cb85c",   # green
    "#3b82d6",   # blue
    "#7a4fc4"]  # violet]   # pink -> purple -> blue -> green -> gold -> orange
cmap = LinearSegmentedColormap.from_list("V_cmap", cols)
norm = LogNorm(vmin=V_values[1], vmax=V_max) 

# PLOT
fig, (ax_001, ax_bell1, ax_cub) = plt.subplots(3,1, figsize=(7, 5), sharex=True, height_ratios=(2,2,1))
plt.subplots_adjust(hspace=0.35)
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
ax_cub.set_ylabel(r"$\Delta / 2\pi$ (MHz)",  fontsize = 12)
ax_cub.plot(times*1e6, delta_vals/(2*np.pi*10**6), color="grey", alpha=0.5, lw=1)

ax_cub.tick_params(axis="y")
ax_cub.tick_params(axis="y")

for V in V_values[1:]:
    #evolve state for varying V
    psi_t = evolve(times, V, False)
    alpha = 0.05 + 0.95 * (V / V_max) #colour gets darker for larger V
    ax_001.plot(times*1e6, np.abs(psi_t[:, 0])**2, color=cmap(norm(V)), alpha = 0.4, lw=1)
    ax_bell1.plot(times*1e6, bell_fidelity(psi_t), color=cmap(norm(V)), alpha = 0.4, lw=1)
    
    F_final.append(bell_fidelity(psi_t)[-1])
    P00_final.append(np.abs(psi_t[-1, 0])**2)
    P11_final.append(np.abs(psi_t[-1, 3])**2)

#convert to np arrays
F_final, P00_final, P11_final = map(np.array, (F_final, P00_final, P11_final))

ax_001.set_xlim(0, 1)
ax_001.set_ylim(0, 1)
ax_bell1.set_xlim(0, 1)
ax_bell1.set_ylim(0, 1)
ax_cub.set_xlim(0, 1)
ax_cub.set_ylim(-50, 50)


ax_001.set_ylabel(r"$P_{|00\rangle}$", fontsize = 14)
ax_bell1.set_ylabel(r"$F$",  fontsize = 14)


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



ax_bell1.tick_params(axis='both', which='major', labelsize=14)
ax_cub.tick_params(axis='both', which='major', labelsize=14)
ax_001.tick_params(axis='both', which='major', labelsize=14)

ax_bell1.spines["top"].set_visible(False)
ax_bell1.spines["right"].set_visible(False)
ax_cub.spines["top"].set_visible(False)
ax_cub.spines["right"].set_visible(False)
ax_001.spines["top"].set_visible(False)
ax_001.spines["right"].set_visible(False)


ax_cub.set_xlabel("Time (µs)", fontsize = 14)

sm = ScalarMappable(cmap=cmap, norm=norm)
cbar = fig.colorbar(sm, ax=[ax_001, ax_bell1, ax_cub])
cbar.set_label("V")



P00_V0,   Pb_V0   = np.abs(psi_V0[:, 0])**2,   bell_fidelity(psi_V0)



t_onset = times[np.argmax(P00_V0 < 0.99)]
print("Onset (P00<0.99):", t_onset*1e6, "us, Delta/Omega =", Delta(t_onset)/Omega0)

print("Delta = 0 at 0.5 us")
print("P00 min time  V=0   :", times[np.argmin(P00_V0)]*1e6, "us")

def pct_err(num, ref):
    return 100 * abs(num - ref) / abs(ref)


P00_numeric = np.abs(psi_static[:, 0])**2
Pbell_numeric = bell_fidelity(psi_static)

t_bell_0   = np.pi / (2 * Omega0)          # V = 0, Bell F max   (0.25 µs)
t_p00_0    = np.pi / Omega0  

t_bell_num0  = times[np.argmax(Pbell_numeric)]
t_p00_num0   = times[np.argmin(P00_numeric)]

print("V = 0")
print(f"Bell F peak time error: {pct_err(t_bell_num0, t_bell_0):.3f} %")
print(f"P00 min time error:     {pct_err(t_p00_num0, t_p00_0):.3f} %")

print("V = 0")
print(f"Bell F peak time: {t_bell_num0*1e6:.4f} µs")
print(f"P00 min time:     {t_p00_num0*1e6:.4f} µs")


P00_an = np.load("P00_tindep_an.npy")
Pbell_an = np.load("Pbell_tindep_an.npy")

def pct_err(num, ref):
    return 100 * abs(num - ref) / abs(ref)

m = times <= 0.5e-6                       # first peak only
i_n = np.argmax(Pbell_numeric[m]);  i_a = np.argmax(Pbell_an[m])
print("Δ=0 validation")
print(f"F peak error:    {pct_err(Pbell_numeric[m][i_n], Pbell_an[m][i_a]):.2e} %")
print(f"F peak time err: {pct_err(times[m][i_n], times[m][i_a]):.2e} %")
print(f"P00 min abs err: {abs(P00_numeric.min() - P00_an.min()):.2e}")


plt.show()