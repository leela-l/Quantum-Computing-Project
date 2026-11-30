import numpy as np
from numpy.linalg import eigh
import matplotlib.pyplot as plt
from scipy import constants
from scipy.stats import gaussian_kde
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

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

#Plot both minus residuals
fig, (ax1_p00, ax1_pbell) = plt.subplots(2,1, figsize=(10,5), sharex=True)


psi_t0 = np.array([evolve(H(0), psi0, t) for t in times])

# numerical results at V = 0, Delta = 0
P00_numeric = np.abs(psi_t0[:, 0])**2
Pbell_numeric = bell_fidelity(psi_t0)



print("Max V = 0 fidelity: ", np.max(Pbell_numeric))




cols = ["#f7a8c8",   # pink
    "#ee5f6f",   # red
    "#f08a3c",   # orange
    "#f2c94c",   # yellow
    "#5cb85c",   # green
    "#3b82d6",   # blue
    "#7a4fc4"]  # violet]   # pink -> purple -> blue -> green -> gold -> orange
cmap = LinearSegmentedColormap.from_list("V_cmap", cols)
norm = LogNorm(vmin=V_values[1], vmax=V_max) 



ax1_p00.plot(times*1e6, P00_numeric, color="#00c2d6", lw = 2)
ax1_pbell.plot(times*1e6, Pbell_numeric, color="#00c2d6", lw = 2) 
fidelities = []

V_large =  Omega*10000
psi_t_big_v = np.array([evolve(H(V_large), psi0, t) for t in times])

P00_numeric_big_v = np.abs(psi_t_big_v[:, 0])**2
Pbell_numeric_big_v = bell_fidelity(psi_t_big_v)

#indexing for 1 till end of array bc first one should be blue (Fig 5.1)
for V in V_values[1:]:
    psi_t = np.array([evolve(H(V), psi0, t) for t in times])
    #Scale time axis *1e6
    #abs**2 is probability
    frac = (V / V_max) #colour gradient
    alpha = 0.15 + 0.85 * frac 
    #print(frac)
    ax1_p00.plot(times*1e6, np.abs(psi_t[:, 0])**2, color=cmap(norm(V)), alpha  = 0.4, lw=0.8)
    ax1_pbell.plot(times*1e6, bell_fidelity(psi_t), color=cmap(norm(V)), alpha = 0.4, lw=1)
    fidelities.append(np.max(bell_fidelity(psi_t)))




# psi_t still holds the V = V_max evolution from the last loop pass
F_Vmax   = bell_fidelity(psi_t)
P00_Vmax = np.abs(psi_t[:, 0])**2

#argmax returns indicie of largest value
t_bell   = times[np.argmax(F_Vmax)]
mask     = times > 0.3e-6                  # skip the t=0 peak, find the return
t_return = times[mask][np.argmax(P00_Vmax[mask])]


ax1_p00.set_xlim(0, 1)
ax1_p00.set_ylim(0, 1)
ax1_pbell.set_xlim(0, 1)
ax1_pbell.set_ylim(0, 1)


ax1_p00.set_ylabel(r"$P_{|00\rangle}$", fontsize = 14)
ax1_pbell.set_ylabel(r"$F$", fontsize = 14)

# analytic results at V = 0, Delta = 0
P00_analytic = (0.5 + 0.5*np.cos(Omega * times))**2
Pbell_analytic = 0.5 * np.sin(Omega * times)**2


P00_analytic_big_v = np.cos((Omega * times)/np.sqrt(2))**2
Pbell_analytic_big_v = np.sin((Omega * times)/np.sqrt(2))**2

# residuals
res00 = P00_numeric - P00_analytic
resbell = Pbell_numeric - Pbell_analytic

res00_big_v = P00_numeric_big_v - P00_analytic_big_v
resbell_big_v = Pbell_numeric_big_v - Pbell_analytic_big_v

# fractional residuals
frac_res00 = res00/ np.sqrt(np.mean(P00_analytic**2))
frac_resbell = resbell/ np.sqrt(np.mean(Pbell_analytic**2))

ax1_p00.spines["top"].set_visible(False)
ax1_p00.spines["right"].set_visible(False)
ax1_pbell.spines["top"].set_visible(False)
ax1_pbell.spines["right"].set_visible(False)

ax1_pbell.tick_params(axis='both', which='major', labelsize=14)

ax1_p00.tick_params(axis='both', which='major', labelsize=14)


ax1_pbell.set_xlabel("Time (µs)", fontsize = 14)

sm = ScalarMappable(cmap=cmap, norm=norm)
cbar = fig.colorbar(sm, ax=[ax1_p00, ax1_pbell])
cbar.set_label("V")


print("max abs(residual) (00):  ", np.max(np.abs(res00)))
print("max abs(residual) (Bell):", np.max(np.abs(resbell)))

print("rms(residual) (00):  ", np.sqrt(np.mean(res00**2)))
print("rms(residual) (Bell):", np.sqrt(np.mean(resbell**2)))


print("max abs(residual) large V (00):  ", np.max(np.abs(res00_big_v)))
print("max abs(residual) large V (Bell):", np.max(np.abs(resbell_big_v)))

print("rms(residual) large V (00):  ", np.sqrt(np.mean(res00_big_v**2)))
print("rms(residual) large V (Bell):", np.sqrt(np.mean(resbell_big_v**2)))


def pct_err(num, ref):
    return 100 * abs(num - ref) / abs(ref)

def peak_errors(label, y_num, y_an):
    i_n, i_a = np.argmax(y_num), np.argmax(y_an)
    print(f"{label} peak:  F error = {pct_err(y_num[i_n], y_an[i_a]):.3e} %,  "
          f"time error = {pct_err(times[i_n], times[i_a]):.3e} %")

def trough_errors(label, y_num, y_an):
    i_n, i_a = np.argmin(y_num), np.argmin(y_an)
    print(f"{label} min:   abs value error = {abs(y_num[i_n] - y_an[i_a]):.3e},  "
          f"time error = {pct_err(times[i_n], times[i_a]):.3e} %")

print("V = 0")
peak_errors("Bell F", Pbell_numeric, Pbell_analytic)
trough_errors("P00", P00_numeric, P00_analytic)

print("Large V")
peak_errors("Bell F", Pbell_numeric_big_v, Pbell_analytic_big_v)
trough_errors("P00", P00_numeric_big_v, P00_analytic_big_v)

t_bell_0   = np.pi / (2 * Omega)          # V = 0, Bell F max   (0.25 µs)
t_p00_0    = np.pi / Omega                # V = 0, P00 min      (0.5 µs)
t_big      = np.pi / (np.sqrt(2) * Omega) # large V, both       (~0.354 µs)

t_bell_num0  = times[np.argmax(Pbell_numeric)]
t_p00_num0   = times[np.argmin(P00_numeric)]
t_bell_numB  = times[np.argmax(Pbell_numeric_big_v)]
t_p00_numB   = times[np.argmin(P00_numeric_big_v)]

print("V = 0")
print(f"Bell F peak time error: {pct_err(t_bell_num0, t_bell_0):.3f} %")
print(f"P00 min time error:     {pct_err(t_p00_num0, t_p00_0):.3f} %")
print("Large V")
print(f"Bell F peak time error: {pct_err(t_bell_numB, t_big):.3f} %")
print(f"P00 min time error:     {pct_err(t_p00_numB, t_big):.3f} %")


print("V = 0")
print(f"Bell F peak time: {t_bell_num0*1e6:.4f} µs")
print(f"P00 min time:     {t_p00_num0*1e6:.4f} µs")

print("Large V")
print(f"Bell F peak time: {t_bell_numB*1e6:.4f} µs")
print(f"P00 min time:     {t_p00_numB*1e6:.4f} µs")

print(f"Expected: V=0 Bell {np.pi/(2*Omega)*1e6:.4f} µs, "
      f"V=0 P00 {np.pi/Omega*1e6:.4f} µs, "
      f"large V {np.pi/(np.sqrt(2)*Omega)*1e6:.4f} µs")

plt.show()


np.save("P00_tindep_num.npy", P00_numeric)     
np.save("P00_tindep_an.npy", P00_analytic) 
np.save("Pbell_tindep_num.npy", Pbell_numeric)     
np.save("Pbell_tindep_an.npy", Pbell_analytic) 
