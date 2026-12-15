#THIS INTENDS TO DO THE OGW PLOT
import os

save_dir = os.path.expanduser("~/Documents/Magnetogenesis/Plots")
os.makedirs(save_dir, exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import sici
from scipy.stats import linregress


#%%
# Constants
Pi0 = 7e7
xsIN = 0.001
xsFIN = 200    
xsnum = 300
tIN = 0.01
tFIN = 200
tnum = 100
sIN = -1
sFIN = 1
snum = 75
HI = 1e-6
h0 = 0.67
ORD = 4.2e-5*h0**(-2)

#%%
# Grids
xT = np.logspace(np.log10(xsIN), np.log10(xsFIN), xsnum)
tT = np.logspace(np.log10(tIN), np.log10(tFIN), tnum)
sT = np.linspace(sIN, sFIN, snum)

# CN contraction
def contraction(t, s):
    u = (t + s + 1) / 2
    v = (t - s + 1) / 2
    mu = (1 - u**2 - v**2) / (2 * v)
    return (1 + mu**2) * (1 + ((-1 + v * mu)**2) / u**2)

# Π(κ)
def Pi(kappa):
    if np.isscalar(kappa) and kappa >= 50:
        return 0
    if np.isscalar(kappa) and kappa == 0:
        return np.inf
    term1 = 1
    term2 = (2 / kappa**3) * Pi0 * (
        kappa**3 + (4 * kappa**2 - 3) * np.sin(2 * kappa) -
        (kappa**2 - 6) * kappa * np.cos(2 * kappa)
    )
    term3 = (4 / kappa**6) * Pi0**2 * (kappa**2 + 1) * (
        ((kappa**2 - 3) * np.sin(kappa) + 3 * kappa * np.cos(kappa))**2
    )
    return term1 + term2 + term3 if kappa < 50 else 0

#%%
# Vectorize Pi
Pi_vec = np.vectorize(Pi)

# f5[m]
def f5(m):
    arg = 1e-4 * xT[m]
    Ci, Si = sici(arg)
    return (Ci**2 + (np.pi / 2 + Si)**2)

# sub[i, j]
def sub(i, j):
    return -contraction(tT[i], sT[j])

# sub3[m, i, j]
def sub3(m, i, j):
    t = tT[i]
    s = sT[j]
    u = (t + s + 1) / 2 * xT[m]
    v = (t - s + 1) / 2 * xT[m]
    return sub(i, j) * Pi(u) * Pi(v)

#%%
# Compute OGW2
OGW2 = np.zeros(xsnum)
for m in range(xsnum):
    total = 0.0
    for i in range(tnum):
        for j in range(snum):
            total += sub3(m, i, j) * tT[i] * sT[j]
    OGW2[m] = total

#%%

# Final table that will give OGW
prefactor =  2.7e-48 *((tFIN / tIN)**(1 / (tnum - 1)) - 1)
tab2_y = np.array([prefactor * f5(m) * OGW2[m] for m in range(xsnum)])
tab2_x = xT

#%%

#NOW the tangent: Fit tangent line around f/f* = 1e-3, range = [2e-3, 1e-2]
fit_mask = (tab2_x > 1.5e-3) & (tab2_x < 3e-2)
logx_fit = np.log10(tab2_x[fit_mask])
logy_fit = np.log10(tab2_y[fit_mask])
slope, intercept, *_ = linregress(logx_fit, logy_fit)

# Build tangent line in same range
x_tangent = np.logspace(np.log10(1.5e-3), np.log10(3e-2), 100)
y0 = 10**(slope * np.log10(2e-2) + intercept)  # Anchor at 5e-3
y_tangent = y0 * (x_tangent / 2e-2)**slope


#%%
# Plot
plt.figure(figsize=(8, 5))
plt.loglog(tab2_x, tab2_y,  linewidth=2.5, label=r'$\Omega_{\rm GW}(f)$')
plt.loglog(x_tangent, y_tangent, 'r--', linewidth=2.5,
           label=fr'Tangent $\propto f^{{{slope:.2f}}}$')

# Aesthetics
plt.xlabel(r'$f/f_\ast$', fontsize=16)
plt.ylabel(r'$\Omega_{\rm GW}(f)$', fontsize=16)
#plt.title(r'Gravitational Wave Spectrum with Local Tangent Fit')
plt.grid(True, which="both", ls="--", linewidth=0.5, alpha=0.4)
plt.xticks(
    [1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2],
    labels=[r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$', r'$1$', r'$10$', r'$10^2$']
)
plt.xlim(xsIN, xsFIN)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.legend(fontsize=14,loc='best')
plt.tight_layout()
filename = os.path.join(save_dir, "plotOGW1.pdf")
plt.savefig(filename, format='pdf')
plt.show()