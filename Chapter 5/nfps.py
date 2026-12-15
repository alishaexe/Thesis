import matplotlib.pyplot as plt
import numpy as np

import fnl_config as cfg

# ---------------------------------------------------------------------
# All per-template parameters (Ar, sigma, alpha, beta, kl/kh/nl/nm/nh,
# As/Pi0) now live in fnl_config.py and are shared with Allinone.py and
# Compare_Plots.py. Previously this file kept its own copy in a local
# vals() dict, and it was easy for a parameter changed in Allinone.py to
# silently NOT be reflected in the power-spectrum preview plotted here.
# `vals()` is kept as a thin wrapper (same call signature / return order
# every other function in this file already expects) so the rest of the
# script below is unchanged.
# %%
pi = np.pi
n_k = cfg.N_K          # number of k_values in the grid
k_star = cfg.K_STAR
fnl = cfg.FNL

n_f = cfg.N_F


def vals(psform):
    p = cfg.get_ps_params(psform)
    if psform in ("lognormal", "Gaussian"):
        return p["Ar"], p["sigma"]
    if psform == "PL":
        return p["Ar"], p["alpha"]
    if psform == "BPL":
        return p["Ar"], p["alpha"], p["beta"]
    if psform == "DBPL":
        return p["Ar"], p["kl"], p["kh"], p["nl"], p["nm"], p["nh"]
    if psform == "USR":
        return p["As"], p["Pi0"]
    if psform == "Mono":
        return p["Ar"]


nl, nm, nh = vals("DBPL")[3:]


kinit, kfin = cfg.get_k_range()   # -4, 2 for USR, -4, 4 for everything else



def sqrt(x):
    return np.sqrt(x)

def sin(theta):
    return np.sin(theta)

def cos(theta):
    return np.cos(theta)

def log(x):
    return np.log(x)

def ddg(x, epsilon=0.1):
    #Dirac delta of the log
    return (1 / (epsilon * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (x / epsilon)**2)

# %%

props = dict(boxstyle='square', facecolor='white', alpha=1)

def PS(k, ps, kstar=k_star): 

    if ps == "lognormal":
    # lognormal power spectrum with amplitude width and peak mode
        Ar, sigma = vals("lognormal")
        spectrum = (Ar/(sqrt(2*pi*sigma**2)))*np.exp((-1/(2*sigma**2))*(log(k/kstar))**2)
        return spectrum
    
    if ps == "Gaussian":
    # Gaussian shaped spectrum
        Ar, sigma = vals("Gaussian")
        spectrum = (k/kstar)**3 * Ar/sqrt(2*pi*(sigma*kstar)**2)*np.exp(-(k-kstar)**2/(2*sigma**2))
        return spectrum
    
    if ps == "PL":
    # Power law
        Ar, alpha = vals("PL")
        spectrum = Ar*(k/kstar)**1*np.exp(-1*(k/kstar-1))
        return spectrum
    
    if ps == "BPL":
    # Broken Power Law
        Ar, alpha, beta = vals("BPL")
        spectrum = Ar * 1/((k/kstar)**(-alpha)+(k/kstar)**beta)
        return spectrum
    
    if ps == "DBPL":
    # Double BPL
        Ar, kl, kh, nl, nm, nh = vals("DBPL")
        spectrum = Ar * 1/((k/kl)**-nl + (k/kl)**-nm + (kh/kl)**-nm * (k/kh)**-nh)
        return spectrum
        
    if ps == "USR":
    # Ultra Slow Roll
        As, Pi0 = vals("USR")
        x = k / kstar
        term1 = 1 - Pi0 * (28 * x**2 * (6255 - 2578 * x**2)) / (15 * (8757 + 1645 * x**2 + 153 * x**4))
        term2 = (Pi0**2) * (700 * x**4) / (9 * (175 + 35 * x**2 + 4 * x**4))
        spectrum = As*(term1 + term2)
        
        return spectrum
    
    if ps == "Mono":
        Ar = vals("Mono")
        spectrum = Ar*ddg(np.log(k/kstar))
        
        return spectrum
    



psform = ["lognormal", "Gaussian", "PL", "BPL", "DBPL", "USR", "Mono"]


def pl_nf(k, n_f):
    # true power law: f^2 = (k/k*)^(2 n_f)
    return (k / k_star) ** (2 * n_f)

def log_nf(k, n_f):
    # OLD leading-log form, kept for comparison only
    nf_term = (1 + (n_f * log(k/k_star))) * (1 + (n_f * log(k/k_star)))
    return nf_term

def tanh_nf(k, n_f):
    f_tanh = np.tanh((k / k_star) ** n_f)          # single leg weight, f(k)
    return (f_tanh * f_tanh) / np.tanh(1.0)**2      # normalized f^2(k), so f^2(k*) = 1
    
k_vals = np.logspace(kinit, kfin, n_k)
# %%

def interinfo(ps):
    if ps == "lognormal":
        Ar, sigma = vals("lognormal")
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'$A= {A}$'.format(A = Ar),
        r'$\sigma = {s}$'.format(s = sigma)
        ))
        return textstr1
    
    elif ps == "Gaussian":
        Ar, sigma = vals("Gaussian")
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'$A= {A}$'.format(A = Ar),
        r'$\sigma = {s}$'.format(s = sigma)
        ))
        return textstr1
    
    elif ps == "BPL":
        Ar, alpha, beta = vals("BPL")
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'$\alpha=$ {a}, $\beta=$ {b}'.format(a=alpha, b = beta),
        r'$A= {A}$'.format(A = Ar)))
        return textstr1
    
    elif ps == "PL":
        Ar, alpha = vals("PL")
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'$\alpha=$ {a}'.format(a=alpha),
        r'$A= {A}$'.format(A = Ar)
        ))
        return textstr1
    
    elif ps == "DBPL":
        Ar, kl, kh, nl, nm, nh = vals("DBPL")
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'$A_r = {A}$'.format(A = Ar),
        r'$k_l = {kl}$, $k_h = {kh}$'.format(kl = kl, kh = kh),
        r'$n_l = {nl}$, $n_m = {nm}$'.format(nl = nl, nm = nm),
        r'$n_h = {nh}$'.format(nh = nh)
        ))
        return textstr1
    
    elif ps == "USR":
        As, Pi0 = vals("USR")
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'$A_s = {As}$'.format(As = As),
        r'$\Pi_0 = {pi0}$'.format(pi0 = Pi0)
        
        ))
        return textstr1
    
    elif ps == "Mono":
        Ar = vals("Mono")
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'$A= {A}$'.format(A = Ar)))
        return textstr1
    
    # else:
    #     textstr1 = '\n'.join((
    #     r'{ps}'.format(ps=ps),
    #     r'$A= {A}$'.format(A = Ar)))
    #     return textstr1
# %%

fig = plt.figure(figsize=(8, 6))
gs = fig.add_gridspec(2, hspace=0)
axs = gs.subplots(sharex=True)
ax1 = axs[0]
ax2 = axs[1]
ax1.loglog(k_vals, pl_nf(k_vals, n_f), "darkorange", label="PL running" )
ax2.loglog(k_vals, tanh_nf(k_vals, n_f), "green", label = "tanh running" )
ax1.set_ylabel(r"f$^2_{\rm nl}(k)$", fontsize=14)

ax2.set_xlabel("k", fontsize=14)
ax2.set_ylabel(r"f$^2_{\rm nl}(k)$", fontsize=14)

for ax in axs:
    ax.set_xlim(1e-3,1e3)
    ax.label_outer()
    ax.grid(which='both', linestyle='--', linewidth=0.5)
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.legend()
plt.savefig(f'{cfg.PLOT_DIR}/nf_vs_k.png', bbox_inches='tight')

plt.show()
    

# %%

# for i in range(len(psform)):
#     # fig, (ax1, ax2) = plt.subplots(2, figsize=(8, 6), sharex = True)
#     fig = plt.figure(figsize=(8, 6))
#     gs = fig.add_gridspec(2, hspace=0)
#     axs = gs.subplots(sharex=True)
#     ax1 = axs[0]
#     ax2 = axs[1]
    
#     fig.suptitle(psform[i], fontsize=18)
#     ax1.loglog(k_vals, PS(k_vals, psform[i]), "darkorange", label="log nf" )
#     ax2.loglog(k_vals, PS(k_vals, psform[i]), "green", label = "tanh nf" )

#     # ax1.set_title("log nf", fontsize=14)
#     ax1.set_ylabel("PS(k)*nf(k)", fontsize=14)
    
#     ax2.set_xlabel("PS(k)*nf = 15", fontsize=14)
#     ax2.set_ylabel("PS(k)*nf(k)", fontsize=14)

#     for ax in axs:
#         ax.label_outer()
#         ax.grid(which='both', linestyle='--', linewidth=0.5)
#         ax.tick_params(axis='both', which='major', labelsize=14)
#         ax.legend()
#     # plt.savefig('/Users/alisha/Documents/FNL/plots/PSnf_vs_constnf_{ps}.png'.format( ps = psform[i]), bbox_inches='tight')

#     plt.show()

# %%


# for i in range(len(psform)):
#     # fig, (ax1, ax2) = plt.subplots(2, figsize=(8, 6), sharex = True)
#     fig = plt.figure(figsize=(8, 6))
#     gs = fig.add_gridspec(2, hspace=0)
#     axs = gs.subplots(sharex=True)
#     ax1 = axs[0]
#     ax2 = axs[1]
    
#     # fig.suptitle(psform[i], fontsize=18)
#     ax1.loglog(k_vals, PS(k_vals, psform[i]), "darkorange", label="Gaussian" )
#     ax2.loglog(k_vals, PS(k_vals, psform[i]), "green", label = "PL" )

#     # ax1.set_title("log nf", fontsize=14)
#     ax1.set_ylabel("PS(k)", fontsize=14)
    
#     ax2.set_xlabel("k", fontsize=14)
#     # ax2.set_ylabel("PS(k)*nf(k)/(PS(k)*nf0) nf0 = 15", fontsize=14)

#     for ax in axs:
#         ax.label_outer()
#         ax.grid(which='both', linestyle='--', linewidth=0.5)
#         ax.tick_params(axis='both', which='major', labelsize=14)
#         ax.legend()
#     # plt.savefig('/Users/alisha/Documents/FNL/plots/PSnf_vs_constnf_{ps}.png'.format( ps = psform[i]), bbox_inches='tight')

#     plt.show()
# %%

# fig = plt.figure(figsize=(8, 6))
# gs = fig.add_gridspec(2, hspace=0)
# axs = gs.subplots(sharex=True)
# ax1 = axs[0]
# ax2 = axs[1]

# # fig.suptitle(psform[i], fontsize=18)
# ax1.loglog(k_vals, PS(k_vals, psform[1])**3*log_nf(k_vals, n_f)**2, "darkorange", label="Gaussian" )
# ax2.loglog(k_vals, PS(k_vals, psform[2])**3*log_nf(k_vals, n_f)**2, "green", label = "PL" )

# # ax1.set_title("log nf", fontsize=14)
# ax1.set_ylabel("PS(k)**3 nf**2", fontsize=14)

# ax2.set_xlabel("k", fontsize=14)
# # ax2.set_ylabel("PS(k)*nf(k)/(PS(k)*nf0) nf0 = 15", fontsize=14)

# for ax in axs:
#     ax.label_outer()
#     ax.set_ylim(1e-13, 1e-9)
#     ax.grid(which='both', linestyle='--', linewidth=0.5)
#     ax.tick_params(axis='both', which='major', labelsize=14)
#     ax.legend()
# # plt.savefig('/Users/alisha/Documents/FNL/plots/PSnf_vs_constnf_{ps}.png'.format( ps = psform[i]), bbox_inches='tight')

# plt.show()

# %%
for i in range(len(psform)):
    plt.figure(figsize=(8, 6))
    plt.loglog(k_vals, PS(k_vals, psform[i]), "darkorange" )
    plt.text(0.5, 0.20, interinfo( psform[i]), ha='center', fontsize=14, bbox = props, transform=plt.gcf().transFigure)

    plt.grid(which='both', linestyle='--', linewidth=0.5)
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.ylabel(r"$\mathcal{P}(k)$", fontsize = 16)
    plt.xlabel(r"$k/k_\star$", fontsize = 16)
    if psform[i]== "Gaussian":
        plt.ylim(1e-26,1e-2)
    if psform[i] == "PL":
        plt.ylim(1e-12, 1e-2)   # exponential cutoff makes P(k) tiny at large k
    # plt.ylim(1e-12,1e-4)
    plt.xlim(1e-3,1e3)
    if psform == "DBPL":
        plt.savefig(f'{cfg.PLOT_DIR}/PS_{psform[i]}_nl{nl}_nm{nm}_nh{nh}.png', bbox_inches='tight')
    else:
        plt.savefig(f'{cfg.PLOT_DIR}/PS_{psform[i]}.png', bbox_inches='tight')

    plt.show()
    
# %%
i = 4
plt.figure(figsize=(8, 6))
plt.loglog(k_vals, PS(k_vals, psform[i]), "darkorange" )
plt.text(0.5, 0.20, interinfo( psform[i]), ha='center', fontsize=14, bbox = props, transform=plt.gcf().transFigure)

plt.grid(which='both', linestyle='--', linewidth=0.5)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.ylabel(r"$\mathcal{P}(k)$", fontsize = 16)
plt.xlabel(r"$k/k_\star$", fontsize = 16)
if psform[i]== "Gaussian":
    plt.ylim(1e-26,1e-2)
# plt.ylim(1e-12,1e-4)
plt.xlim(1e-3,1e3)
if psform[i] == "DBPL":
    plt.savefig(f'{cfg.PLOT_DIR}/PS_{psform[i]}_nl{nl}_nm{nm}_nh{nh}.png', bbox_inches='tight')
else:
    plt.savefig(f'{cfg.PLOT_DIR}/PS_{psform[i]}.png', bbox_inches='tight')

plt.show()

# %%
