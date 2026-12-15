import matplotlib.pyplot as plt
import time
import numpy as np
from labellines import labelLine, labelLines
from scipy.interpolate import interp1d

import fnl_config as cfg
# import cosmo_redshift as cr


def to_omega0(k, omega_c, fstar):
    """
    Convert Omega_GW,c(k) (the raw quantity Allinone.py saves) to today's
    Omega_GW,0(f) at the frequency this panel is actually displaying,
    f = k*fstar - applying footnote 4's redshift factor
    Returns (f, Omega_GW,0) ready to unpack straight into plt.loglog(*...).
    """
    f = k * fstar
    # 2.9e-5 = Omega_r0 * (g*_0 / g*_c)^(1/3) with Omega_r0 h^2 = 4.2e-5, h = 0.67,
    # g*_0 = 3.36, g*_c = 106.75 (Eq. 5.28 of the thesis with numbers plugged in).
    # Totals are formed from signed sectors; |.| only for log-scale display.
    return f, 2.9e-5*np.abs(omega_c)




# ---------------------------------------------------------------------
# psform, nfform, fnl, n_f, k_star and every per-template parameter
# (Ar, sigma, alpha, beta, kl/kh/nl/nm/nh, As/Pi0) now come from
# fnl_config.py - the SAME file Allinone.py used to produce the .npy
# files this script loads below. There is no separate copy to keep in
# sync by hand any more: if Allinone.py was run with psform="DBPL" and
# nl=4, this script automatically looks for (and labels) that exact run.
# %%
pi = np.pi
Pi0 = 1e3
n_k = cfg.N_K            # number of k_values in the grid
k_star = cfg.K_STAR      # 0.05 for USR # using 1 for most things but using 10**-1.5 for oscillation temp
fnl = cfg.FNL
n_f = cfg.N_F
sig = 0.8

H0 = 100*0.67*10**(3)/(3.086*10**(22)) #1/seconds


kfin = 5

txt = 14
labs = 22
#For usr kvals are different -4, 1 or 2

k_vals = np.logspace(-3, 3, 200)

props = dict(boxstyle='square', facecolor='white', alpha=0.7)

# psform = cfg.recall_psform()  # automatically whatever Allinone.py was
                               # last run with - override with an explicit
                               # string here if you want to look at an
                               # older run instead, e.g. psform = "DBPL"

psform = "PL"

# --- overrides used by make_all_plots.py (ignored when you run this file by hand) ---
import os, json
psform = os.environ.get("FNL_PSFORM", psform)
if os.environ.get("FNL_DBPL"):
    cfg.PS_PARAMS["DBPL"] = json.loads(os.environ["FNL_DBPL"])
_SKIP = set(os.environ.get("FNL_SKIP_FORMS", "").split(",")) - {""}

def have(nf):
    """True if both the running and constant runs for template nf exist (and nf isn't skipped)."""
    return (nf not in _SKIP
            and os.path.exists(cfg.data_path(sca_dep=True, nfform=nf, psform=psform))
            and os.path.exists(cfg.data_path(sca_dep=False, nfform=nf, psform=psform)))

def load(sca_dep, nf):
    """Load a saved run, or return None if it is missing/skipped."""
    return np.load(cfg.data_path(sca_dep=sca_dep, nfform=nf, psform=psform)) if have(nf) else None

print(f"Compare_Plots: psform={psform}, templates available: {[nf for nf in ('pl', 'tanh') if have(nf)]}")

_p = cfg.get_ps_params(psform)
Ar = _p.get("Ar")
sigma = _p.get("sigma")
alpha = _p.get("alpha")
beta = _p.get("beta")
kl = _p.get("kl")
kh = _p.get("kh")
nl = _p.get("nl")
nm = _p.get("nm")
nh = _p.get("nh")
As = _p.get("As")
Pi0 = _p.get("Pi0", Pi0)
if psform == "USR":
    n_f = _p.get("n_f", 0.5)


def interinfo(nff, fstar, ps=psform):
    if ps == "lognormal":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$A= {A}$'.format(A = Ar),
        r'$\sigma = {s}$'.format(s = sigma),
        r'$f_\star=$ {f}'.format(f=fstar)
        ))
        return textstr1
    
    elif ps == "Gaussian":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$A= {A}$'.format(A = Ar),
        r'$\sigma = {s}$'.format(s = sigma),
        r'$f_\star=$ {f}'.format(f=fstar)
        ))
        return textstr1
    
    elif ps == "PL":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$A= {A}$'.format(A = Ar),
        r'$\alpha=$ {a}'.format(a=alpha),
        r'$f_\star=$ {f}'.format(f=fstar)))
        return textstr1
    
    elif ps == "BPL":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$\alpha=$ {a}, $\beta=$ {b}'.format(a=alpha, b = beta),
        r'$A= {A}$'.format(A = Ar),
        r'$f_\star=$ {f}'.format(f=fstar)))
        return textstr1
    
    elif ps == "DBPL":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$A_r = {A}$'.format(A = Ar),
        r'$k_l = {kl}$, $k_h = {kh}$'.format(kl = kl, kh = kh),
        r'$n_l = {nl}$, $n_m = {nm}$'.format(nl = nl, nm = nm),
        r'$n_h = {nh}$, $f_\star= {f}$'.format(nh = nh,f=fstar)
        # r'$f_\star=$ {f}'.format(f=fstar)
        ))
        return textstr1
    
    elif ps == "USR":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$A_s = {As}$'.format(As = As),
        r'$f_\star=$ {f}'.format(f=fstar),
        r'$\Pi_0 = {pi0}$'.format(pi0 = Pi0)
        
        ))
        return textstr1
    
    else:
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$A= {A}$'.format(A = Ar),
        r'$f_\star=$ {f}'.format(f=fstar)))
        return textstr1
    
def info(nff, ps=psform, nf = n_f):
    if ps == "lognormal" or ps == "Gaussian":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$fNL = {fnl}$'.format(fnl = fnl),
        r'$A_r = {A}$'.format(A = Ar),
        r'$\sigma = {sig}$'.format(sig = sig),
        r'Scale dep nf $= {nf}$'.format(nf = n_f)))
        return textstr1
    
    if ps == "PL":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$fNL = {fnl}$'.format(fnl = fnl),
        r'$A_r = {A}$'.format(A = Ar),
        r'$\alpha = {alpha}$'.format(alpha = alpha),
        r'Scale dep nf $= {nf}$'.format(nf = n_f)))
        return textstr1
    
    if ps == "BPL":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$fNL = {fnl}$'.format(fnl = fnl),
        r'Scale dep nf $= {nf}$'.format(nf = n_f),
        r'$A_r = {A}$'.format(A = Ar),
        r'$\alpha = {alpha}$'.format(alpha = alpha),
        r'$\beta = {beta}$'.format(beta = beta)))
        return textstr1
    
    if ps == "DBPL":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$fNL = {fnl}$'.format(fnl = fnl),
        r'$nf = {nf}$'.format(nf = n_f),
        r'$A_r = {A}$'.format(A = Ar),
        r'$k_l = {kl}$'.format(kl = kl),
        r'$k_h = {kh}$'.format(kh = kh),
        r'$n_l = {nl}$'.format(nl = nl),
        r'$n_m = {nm}$'.format(nm = nm),
        r'$n_h = {nh}$'.format(nh = nh)
        ))
        return textstr1
    
    if ps == "USR":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$fNL = {fnl}$'.format(fnl = fnl),
        r'$A_s = {As}$'.format(As = As),
        r'$\Pi_0 = {pi0}$'.format(pi0 = Pi0)
        ))
        return textstr1
    
    else:
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{}'.format(cfg.NF_NAMES.get(nff, nff)),
        r'$fNL = {fnl}$'.format(fnl = fnl),
        r'$nf = {nf}$'.format(nf = n_f),
        r'$A= {A}$'.format(A = Ar)))
        return textstr1


# frequency pivots (lisa-band / pta-band) - now looked up from the same
# fnl_config.FSTAR table instead of a separate if-ladder here.
fstarl = cfg.get_fstar("lisa", psform)
fstarp = cfg.get_fstar("pta", psform)

# %%


# All four runs (scale-indep/scale-dep x log/tanh) are located the exact
# same way Allinone.py saved them - via cfg.data_path(). This replaces the
# ~70-line if/elif ladder that used to rebuild each filename by hand (and
# had to be kept in sync with the equivalent ladder in Allinone.py).
_nsl, _sl = load(False, "pl"), load(True, "pl")
_nst, _st = load(False, "tanh"), load(True, "tanh")
if _sl is not None:
    k1, Onslog = _nsl[:, 0], _nsl[:, 1]
    k3, Oslog = _sl[:, 0], _sl[:, 1]
if _st is not None:
    k2, Onstanh = _nst[:, 0], _nst[:, 1]
    k4, Ostanh = _st[:, 0], _st[:, 1]

#%%

size = 16
wid = 3


def plot_PLS():
    pls = np.load(cfg.ext('PLS_combined'))
    plt.text(2e-5, 4e-10, r'LISA-ET syn', color='darkorange', fontsize=size, rotation=-55)
    plt.loglog(pls[:,0], pls[:,1], '--', linewidth = wid,  color = "darkorange")


def plot_DECIGO():
    decigo = np.load(cfg.ext('decigo_PLS'))
    plt.text(1e-2, 4e-15, r'DECIGO', color='BLUE', fontsize=size, rotation=-25)
    plt.loglog(decigo[:,0], decigo[:,1], '-', linewidth = wid, label = "DECIGO", color = "blue")

h2 = 0.68**2

#NANOgrav
def plot_Nano():
    PTA = np.loadtxt(cfg.ext('nanograv_PTA'), delimiter=',', skiprows=1)
    freqs = PTA[:, 0]
    Nano_GW = PTA[:, 3] #calculated using H0=67.4 km/s/Mpc = 67.4*1e3/1/3e22 s^-1 to match the paper 
    nx = freqs[0]
    ny = Nano_GW[0]
    nanocol = 'indigo'
    plt.text(2.5e-9, 1e-9, r'Nanograv', color = nanocol, fontsize = size, rotation = 35)
    plt.loglog(freqs[Nano_GW<1e-5], Nano_GW[Nano_GW<1e-5], label = r"NANOGrav", color = nanocol, linewidth = wid)
    plt.vlines(nx, ny, ny+1e-5, colors=nanocol, linestyles='--', linewidth = wid)


# arxiv 2002.04615
def plot_SKA():
    SKA = np.loadtxt(cfg.ext('SKA'), skiprows=10)
    freqska = 10**SKA[:,0]
    omegska = 10**SKA[:,1]/h2
    
    x1 = freqska[0]
    y1 = omegska[0]
    
    skacol = 'mediumorchid'
    plt.text(3e-9, 7e-14, r'SKA', color=skacol, fontsize = size, rotation = 50)
    plt.loglog(freqska[omegska<1e-5], omegska[omegska<1e-5], label = r"SKA", color = skacol, linewidth = wid)
    plt.vlines(x1, y1, y1+1e-5, colors=skacol, linestyles='--', linewidth = wid)

def plot_IPTA():
    IPTA = np.loadtxt(cfg.ext('IPTA'), skiprows=10)
    freqipta = 10**IPTA[:,0]
    omegipta = 10**IPTA[:,1]/h2
    
    ix1 = freqipta[0]
    iy1 = omegipta[0]
    
    iptacol = 'blueviolet'
    plt.loglog(freqipta[omegipta<1e-5], omegipta[omegipta<1e-5], label = r"IPTA", color = iptacol, linewidth = wid)
    plt.vlines(ix1, iy1, iy1+1e-5, colors=iptacol, linestyles='--', linewidth = wid)
    plt.text(2e-9, 6e-13, r'IPTA', color = iptacol, fontsize = size, rotation = 50)
    
def plot_aLIGO():
    LV = np.genfromtxt(cfg.ext('LIGOVIRGO_design'), delimiter=',')
    fLV = LV[:, 0]
    OmegaLV = LV[:, 1]
    # ALIGOVIRGO = interp1d(fLV, OmegaLV)
    # OmegaLVh2 = ALIGOVIRGO(fLV)
    plt.loglog(fLV[OmegaLV<1e-5], OmegaLV[OmegaLV<1e-5], linestyle='-', linewidth=wid, color='green')

    plt.text(15, 5e-9, r'aLIGO', color='darkgreen', fontsize=size)

def plot_LIGO():
    
    # Read the data from the file
    LIGOsensitivity = np.genfromtxt(cfg.ext('LIGO_sensitivity'), delimiter=',')
    fLIGOsensitivity = LIGOsensitivity[:, 0]
    OmegaLIGOsensitivity = LIGOsensitivity[:, 1]/h2
    # ALIGOVIRGO = interp1d(fLIGOsensitivity, OmegaLIGOsensitivity)
    # OmegaLIGOsensitivity =  ALIGOVIRGO(fLIGOsensitivity)
    plt.loglog(fLIGOsensitivity[OmegaLIGOsensitivity<1e-5], OmegaLIGOsensitivity[OmegaLIGOsensitivity<1e-5], linestyle='-', color='black', linewidth=wid)
    # max_y = max(1e-5)
    plt.text(27, 6e-8, r'LIGO', color='black', fontsize=size)
    plt.fill_between(fLIGOsensitivity[OmegaLIGOsensitivity<1e-5], OmegaLIGOsensitivity[OmegaLIGOsensitivity<1e-5], y2=1e-5, color='gray', alpha=0.4)  # Fill area above the curve

def plot_LISA():
    plt.text(1.5e-2, 1e-11, r'LISA', color='green', fontsize=size, rotation=50)
    LISA = np.load(cfg.ext('PLS_lisa'))
    fl = LISA[:,0][LISA[:,0]<1e-1]
    Omegal = LISA[:,1][LISA[:,0]<1e-1]
    plt.loglog(fl, Omegal, linestyle='-', color='green', linewidth=wid)
    
def plot_ET():
    plt.text(2, 12.5e-12, r'ET', color='limegreen', fontsize=size, rotation=-60)
    # Read the data from the file
    ET = np.load(cfg.ext('PLS_ET'))
    fET = ET[:, 0][ET[:,0]>1e0]
    OmegaET = ET[:, 1][ET[:,0]>1e0]
    plt.loglog(fET, OmegaET, linestyle='-', color='limegreen', linewidth=wid)

def plot_BBN(mag):
    bbnx = np.logspace(-12, 3, 10)
    bbny = np.ones(10)*1e-5

    plt.loglog(bbnx, bbny, linewidth = 3, color = 'grey', label = "BBN")
    plt.fill_between(bbnx, bbny, y2 = 1e-3,  color = "grey", alpha = 0.6)
    if mag == "lisa":
        plt.text(3e-2, 1.5e-5, "BBN", color = "white", fontsize = 22)
    if mag == "pta":
        plt.text(2e-9, 1.5e-5, "BBN", color = "white", fontsize = 22)

def plot_MuARES():
    
    # Read the data from the file
    MuARES = np.genfromtxt(cfg.ext('MuARES'), delimiter=',')
    fMuARES = MuARES[:, 0]
    OmegaMuARES = MuARES[:, 1]/h2
    OmegaMuARES[-1] = 8e-6 #This is just to stop it going into BBN
    OmegaMuARES[0] = 8e-6
    plt.loglog(fMuARES, OmegaMuARES, linestyle='-', color='deepskyblue', alpha=0.5, linewidth=wid)

    plt.text(1e-4, 2e-16, r'$\mu$Ares', color='deepskyblue', fontsize = 18)


def plot_THEIA():
    TH = np.genfromtxt(cfg.ext('Theia'), delimiter=',')
    fTH = TH[:, 0]
    OmegaTH = TH[:, 1]
    tx = fTH[0]
    ty = OmegaTH[0]
    thecol = "blue"
    plt.loglog(fTH[OmegaTH<1e-5], OmegaTH[OmegaTH<1e-5], linestyle='-', linewidth=wid, color=thecol)
    plt.vlines(tx, ty, ty+1e-5, colors=thecol, linestyles='--', linewidth = wid)

    plt.text(5e-9, 1e-15, r'Theia', color=thecol, fontsize=size, rotation = 30)

# %%

def pos(mag, psform, nfform):
    if mag == "lisa":
        
        if psform == "PL":
            # [log form], [tanh form]
            return [0.77, 0.13], [0.77, 0.13]
        
        elif psform == "lognormal":
            return [0.77, 0.13], [0.77, 0.13]
        
        elif psform == "Gaussian":
            return [0.77, 0.13], [0.77, 0.13]
        
        elif psform == "USR":
            return [0.5, 0.13], [0.5, 0.13]
        
        elif psform == "BPL":
            return [0.77, 0.13], [0.77, 0.13]
        
        elif psform == "DBPL":
            if nl*nm*nh == 0:
                return [0.77, 0.13], [0.77, 0.13]
            if nl*nm*nh == 4*-1*-4:
                return [0.77, 0.13], [0.77, 0.13]
        
        else:
            return [0.3, 0.13], [0.3, 0.13]
        
        
    if mag == "pta":
        if psform == "PL":
            return [0.22, 0.15], [0.22, 0.15]
        
        elif psform == "lognormal":
            return [0.3, 0.13], [0.3, 0.13]
        
        elif psform == "Gaussian":
            return [0.22, 0.4], [0.22, 0.4]
        
        elif psform == "USR":
            return [0.22, 0.4], [0.22, 0.4]
        
        elif psform == "BPL":
            return [0.25, 0.2], [0.25, 0.2]
        
        elif psform == "DBPL":
            if nl*nm*nh == 0:
                return [0.27, 0.48], [0.27, 0.48]
            if nl*nm*nh == 4*-1*-4:
                return [0.27, 0.47], [0.27, 0.48]
        
        else:
            return [0.22, 0.4], [0.22, 0.4]
           
            

# %%
##########################
# BIG GRAPHS
##########################



nfform = "pl" #WATCH THIS VAl
mag = "lisa"
if have(nfform):

    legpos = pos(mag, psform, nfform)

    plt.figure(figsize=(10, 8))

    plot_ET()
    plot_LISA()
    plot_PLS()
    plot_DECIGO()
    plot_BBN(mag)
    plot_MuARES()
    plot_LIGO()
    plot_aLIGO()

    line1, = plt.loglog(*to_omega0(k1, Onslog, fstarl), linestyle='-', color='black', label = r"Constant $\bar f_{\rm NL}$", linewidth = 2.5)
    line2, = plt.loglog(*to_omega0(k3, Oslog, fstarl), linestyle='-', color='red', label = r"Running, $n_f = {nf}$".format(nf = n_f), linewidth = 2.5)
    if psform == "USR" or psform == "Mono":
        plt.legend(handles = [line1, line2],fontsize = 18, loc = 4)
    else:
        plt.legend(handles = [line1, line2],fontsize = 18, loc = 3)


    


    plt.text(legpos[0][0], legpos[0][1], interinfo(nfform, fstarl), ha='center', fontsize=18, bbox = props, transform=plt.gcf().transFigure)

    plt.xlim(1e-5, 1e2)
    # plt.ylim(1e-19, 1e-4)
    plt.ylim(1e-19, 1e-4)

    plt.xscale('log')
    plt.xlabel(r'$f$ (Hz)', fontsize=labs)
    plt.ylabel(r'$\Omega_{GW}$', fontsize=labs)

    plt.grid(which='both', linestyle='--', linewidth=0.5)
    plt.tick_params(axis='both', which='major', labelsize=14) 

    plt.savefig(cfg.plot_path("OmegGW","lisaet", nfform=nfform, psform=psform), bbox_inches='tight')

    plt.show()

# %%

nfform = "pl"
mag = "pta"
if have(nfform):

    legpos = pos(mag, psform, nfform)

    plt.figure(figsize=(10, 8))


    plot_THEIA()
    plot_Nano()
    plot_SKA()
    plot_IPTA()
    plot_BBN(mag)

    line1, = plt.loglog(*to_omega0(k1, Onslog, fstarp), linestyle='-', color='black', label = r"Constant $\bar f_{\rm NL}$", linewidth = 2.5)
    line2, = plt.loglog(*to_omega0(k3, Oslog, fstarp), linestyle='-', color='red', label = r"Running, $n_f = {nf}$".format(nf = n_f), linewidth = 2.5)
    plt.legend(handles=[line1, line2], fontsize = 18, loc = 8)

    if psform == "USR" or psform == "Mono":
        plt.legend(handles = [line1, line2],fontsize = 18, loc = 4)
    else:
        plt.legend(handles = [line1, line2],fontsize = 18, loc = 8)

    plt.text(legpos[0][0], legpos[0][1], interinfo(nfform, fstarp), ha='center', fontsize=18, bbox = props, transform=plt.gcf().transFigure)

    plt.xscale('log')
    plt.xlabel(r'$f$ (Hz)', fontsize=labs)
    plt.ylabel(r'$\Omega_{GW}$', fontsize=labs)


    plt.xlim(1e-11,8e-7)
    plt.ylim(1e-18, 1e-4)

    plt.grid(which='both', linestyle='--', linewidth=0.5)
    plt.tick_params(axis='both', which='major', labelsize=14) 
    plt.savefig(cfg.plot_path("OmegGW", "pta", nfform=nfform, psform=psform), bbox_inches='tight')

    plt.show()



# %%


nfform = "tanh"
mag = "lisa"
if have(nfform):

    legpos = pos(mag, psform, nfform)


    plt.figure(figsize=(10, 8))


    plot_ET()
    plot_LISA()
    plot_PLS()
    plot_DECIGO()
    plot_BBN(mag)
    plot_MuARES()
    plot_LIGO()
    plot_aLIGO()

    line1, = plt.loglog(*to_omega0(k2, Onstanh, fstarl), linestyle='-', color='black', label = r"Constant $\bar f_{\rm NL}$", linewidth = 2.5)
    line2, = plt.loglog(*to_omega0(k4, Ostanh, fstarl), linestyle='-', color='red', label = r"Running, $n_f = {nf}$".format(nf = n_f), linewidth = 2.5)
    if psform == "USR" or psform == "Mono":
        plt.legend(handles = [line1, line2],fontsize = 18, loc = 4)
    else:
        plt.legend(handles = [line1, line2],fontsize = 18, loc = 3)


    plt.text(legpos[1][0], legpos[1][1], interinfo(nfform, fstarl), ha='center', fontsize=18, bbox = props, transform=plt.gcf().transFigure)

    plt.xlim(1e-5, 1e2)
    plt.ylim(1e-19, 1e-4)

    plt.xscale('log')
    plt.xlabel(r'$f$ (Hz)', fontsize=labs)
    plt.ylabel(r'$\Omega_{GW}$', fontsize=labs)

    plt.grid(which='both', linestyle='--', linewidth=0.5)
    plt.tick_params(axis='both', which='major', labelsize=14) 

    plt.savefig(cfg.plot_path("OmegGW", "lisaet", nfform=nfform, psform=psform), bbox_inches='tight')

    plt.show()

# %%

nfform = "tanh"
mag = "pta"
if have(nfform):

    legpos = pos(mag, psform, nfform)

    plt.figure(figsize=(10, 8))


    plot_THEIA()
    plot_Nano()
    plot_SKA()
    plot_IPTA()
    plot_BBN(mag)

    line1, = plt.loglog(*to_omega0(k2, Onstanh, fstarp), linestyle='-', color='black', label = r"Constant $\bar f_{\rm NL}$", linewidth = 2.5)
    line2, = plt.loglog(*to_omega0(k4, Ostanh, fstarp), linestyle='-', color='red', label = r"Running, $n_f = {nf}$".format(nf = n_f), linewidth = 2.5)
    if psform == "USR" or psform == "Mono":
        plt.legend(handles = [line1, line2],fontsize = 18, loc = 4)
    else:
        plt.legend(handles = [line1, line2],fontsize = 18, loc = 8)


    plt.xscale('log')
    plt.xlabel(r'$f$ (Hz)', fontsize=labs)
    plt.ylabel(r'$\Omega_{GW}$', fontsize=labs)

    plt.text(legpos[1][0],legpos[1][1], interinfo(nfform, fstarp), ha='center', fontsize=18, bbox = props, transform=plt.gcf().transFigure)

    plt.xlim(1e-11,8e-7)
    plt.ylim(1e-18, 1e-4)

    plt.grid(which='both', linestyle='--', linewidth=0.5)
    plt.tick_params(axis='both', which='major', labelsize=14)

    plt.savefig(cfg.plot_path("OmegGW", "pta", nfform=nfform, psform=psform), bbox_inches='tight')

    plt.show()

# %%
# =============================================================================
# # Comparing different fnl
# =============================================================================
# Same four runs as k1/k2/k3/k4 above, reloaded here under the ogw* names
# the plots below already expect. cfg.data_path() again removes the need
# to rebuild these filenames by hand per psform.
ogwnsl, ogwl = load(False, "pl"), load(True, "pl")
ogwnst, ogwt = load(False, "tanh"), load(True, "tanh")
# %%
# =============================================================================
# Comp diff fnl
# This one is log and just up in lisa et freq
# =============================================================================
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import UnivariateSpline, make_smoothing_spline



mag="lisa"
nfform = "pl"
if have(nfform):
    plt.figure(figsize=(6, 4))

    plt.loglog(ogwl[:,0]*fstarl, np.abs(ogwl[:,1]), label = r"$\Omega_{GW}$")
    plt.loglog(ogwl[:,0]*fstarl, np.abs(ogwl[:,2]), label = r"$\Omega^{(0)}_{GW}$")
    plt.loglog(ogwl[:,0]*fstarl, np.abs(ogwl[:,3]), label = r"$\Omega^{(1)}_{GW}$")
    plt.loglog(ogwl[:,0]*fstarl, np.abs(ogwl[:,4]), label = r"$\Omega^{(2)}_{GW}$")
    # if psform != "Mono":
    #     plt.loglog(ogwl[:,0]*fstarl, np.abs(ogwl[:,4]), label = r"$\Omega^{(2)}_{GW}$")
    # else:
    #     x = ogwl[:,0]*fstarl
    #     y = ogwl[:,4]
    
    #     valid = np.isfinite(y) & (y > 0)
    #     ysm = make_smoothing_spline(np.log(x[valid]), np.log(y[valid]), lam=0.05)
        # plt.loglog(x[valid], np.exp(ysm(np.log(x[valid]))), label = r"$\Omega^{(2)}_{GW}$")

    plt.legend()


    if psform == "Mono":
        plt.ylim(1e-15,1e-4)
        plt.xlim(1e-5, 1e-1)
    elif psform == "USR":
        plt.ylim(1e-19,1e0)
        # plt.xlim(1e-5,1e1)
    elif psform == "Gaussian":
        plt.xlim(1e-6, 2e-2)
        plt.ylim(1e-13,1e-3)
    elif psform == "BPL":
        plt.xlim(3e-7, 1e-1)
        plt.ylim(1e-15, 1e-5)
    elif psform == "DBPL":
        plt.xlim(1e-6, 1)
        plt.ylim(1e-15, 1e-5)
        if nl == 2:
            plt.ylim(1e-19, 1e-4)
    elif psform =="PL":
        plt.ylim(1e-10,1e-6)
        plt.xlim(1e-6,1e-1)
    else:
        plt.xlim(1e-6,1e-1)
        plt.ylim(1e-12,1e-6)


    plt.xlabel("f(Hz)", fontsize = 14)
    plt.ylabel(r"$\Omega_{GW}$", fontsize = 14)
    plt.grid(which='both', linestyle='--', linewidth=0.5)
    plt.title(interinfo(nfform, fstarl).replace('\n', ' '))

    plt.savefig(cfg.plot_path("FNL", "lisaet", nfform=nfform, psform=psform), bbox_inches='tight')

    plt.show()


# %%


mag="lisa"
nfform = "tanh"
if have(nfform):
    plt.figure(figsize=(6, 4))

    plt.loglog(ogwt[:,0]*fstarl, np.abs(ogwt[:,1]), label = r"$\Omega_{GW}$")
    plt.loglog(ogwt[:,0]*fstarl, np.abs(ogwt[:,2]), label = r"$\Omega^{(0)}_{GW}$")
    plt.loglog(ogwt[:,0]*fstarl, np.abs(ogwt[:,3]), label = r"$\Omega^{(1)}_{GW}$")
    plt.loglog(ogwt[:,0]*fstarl, np.abs(ogwt[:,4]), label = r"$\Omega^{(2)}_{GW}$")
    # if psform != "Mono":
    #     # plt.loglog(ogwt[:,0]*fstarl, np.abs(ogwl[:,4]), label = r"$\Omega^{(2)}_{GW}$")
    # else:
    #     x = ogwt[:,0]*fstarl
    #     y = ogwt[:,4]
    
    #     valid = np.isfinite(y) & (y > 0)
    #     ysm = make_smoothing_spline(np.log(x[valid]), np.log(y[valid]), lam=0.01)
        # plt.loglog(x[valid], np.exp(ysm(np.log(x[valid]))), label = r"$\Omega^{(2)}_{GW}$")

    plt.legend()
    plt.xlabel("f(Hz)", fontsize = 14)
    plt.ylabel(r"$\Omega_{GW}$", fontsize = 14)

    if psform == "Mono":
        plt.ylim(1e-15,1e-4)
        plt.xlim(1e-5, 1e-1)
    elif psform == "USR":
        plt.ylim(1e-19,1e-5)
        # plt.xlim(1e-5,1e1)
    elif psform == "Gaussian":
        plt.xlim(1e-6, 2e-2)
        plt.ylim(1e-13,1e-3)
    elif psform == "BPL":
        plt.xlim(3e-7, 1e-1)
        plt.ylim(1e-15, 1e-5)
    elif psform == "DBPL":
        plt.xlim(1e-6, 1)
        plt.ylim(1e-15, 1e-5)
        if nl == 2:
            plt.ylim(1e-15, 1e-5)
    elif psform =="PL":
        plt.ylim(1e-10,1e-6)
        plt.xlim(1e-6,1e-1)
    else:
        plt.xlim(1e-6,1e-1)
        plt.ylim(1e-12,1e-6)


    plt.title(interinfo(nfform, fstarl).replace('\n', ' '))

    plt.grid(which='both', linestyle='--', linewidth=0.5)

    plt.savefig(cfg.plot_path("FNL", "lisaet", nfform=nfform, psform=psform), bbox_inches='tight')

    plt.show()

