import matplotlib.pyplot as plt
import time
import numpy as np
import jax.numpy as jnp
from jax import jit, vmap, lax
from scipy.stats import qmc
from labellines import labelLine, labelLines
import jax

# 64-bit precision: more accurate but ~2x slower and uses ~2x the memory.
# Off by default so overnight runs don't run out of memory on a laptop.
USE_X64 = False
if USE_X64:
    jax.config.update("jax_enable_x64", True)

import fnl_config as cfg


#%%
# ---------------------------------------------------------------------
# THIS is the file you run, so this is the one place you set what to
# compute for a given run. Everything else (per-template Ar/sigma/alpha/
# beta/kl/kh/nl/nm/nh/As/Pi0, k-range, fnl, n_f, k_star, file paths)
# still comes from fnl_config.py, shared with nfps.py and Compare_Plots.py
# - only psform/nfform live here now, since they're the two things you
# actually change between runs.
# ---------------------------------------------------------------------
psform = "USR"   # "lognormal", "Gaussian", "PL", "BPL", "DBPL", "USR", "Mono"
nfform = "pl"      # "pl" (true power law), "tanh", or "log" (old leading-log form, kept only for comparison)

# Compare_Plots.py always loads BOTH the log and tanh runs for whichever
# psform it's looking at, so to get both halves of the comparison you run
# this script twice per psform - once with nfform="log", once with
# nfform="tanh" - leaving psform unchanged between the two runs.

cfg.remember_psform(psform)  # so Compare_Plots.py can find this run
                              # automatically, without psform being typed
                              # in a second time and risking drifting out
                              # of sync with what you actually computed here

pi = jnp.pi
n_k = cfg.get_n_k(psform)              # number of k_values in the grid
k_star = cfg.K_STAR        # technically in 1e14 Mpc^-1

fnl = cfg.FNL
n_f = cfg.N_F

kinit, kfin = cfg.get_k_range(psform)  # technically in 1e14 Mpc^-1 for k

_p = cfg.get_ps_params(psform)
# unpack into the same local names the rest of the file already uses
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
Pi0 = _p.get("Pi0")

# USR historically used its own n_f default - keep that override, but read
# it from config too instead of hardcoding it a second time here.
if psform == "USR":
    n_f = _p.get("n_f", 0.5)

txt = 12

@jit
def sqrt(x):
    return jnp.sqrt(x)

@jit
def sin(theta):
    return jnp.sin(theta)

@jit
def cos(theta):
    return jnp.cos(theta)

@jit
def log(x):
    return jnp.log(x)

@jit
def ddg(x, epsilon=0.2):
    #Dirac delta of the log
    return (1 / (epsilon * jnp.sqrt(2 * jnp.pi))) * jnp.exp(-0.5 * (x / epsilon)**2)


def mask_ohm(k, o0, o1, o2):
    
    # ogw_masked = np.where(ogw >= 0, ogw, np.nan)
    o0_masked  = np.where(o0  >= 0, o0,  np.nan)
    o1_masked  = np.where(o1  >= 0, o1,  np.nan)
    o2_masked  = np.where(o2  >= 0, o2,  np.nan)
    ogw_masked = np.nansum([o0_masked, o1_masked, o2_masked], axis=0)
    ogw = o0+o1+o2
    # save = np.vstack((k, ogw_masked, o0_masked, o1_masked, o2_masked)).T
    save = np.vstack((k, ogw, o0, o1, o2)).T

    return save
    
# %%

@jit 
def power_spectrum(k, ps = psform, kstar=k_star): 

    
    if ps == "lognormal":
    # lognormal power spectrum with amplitude width and peak mode
        spectrum = (Ar/(sqrt(2*pi)*sigma))*jnp.exp((-1/(2*sigma**2))*(log(k/kstar))**2)
        return spectrum
    
    if ps == "Gaussian":
    # Gaussian shaped spectrum
        spectrum = (k/kstar)**3 * Ar/sqrt(2*pi*(sigma/kstar)**2)*jnp.exp(-(k-kstar)**2/(2*sigma**2))
        return spectrum
    
    if ps == "PL":
    # Power law
        
        spectrum = Ar*(k/kstar)**alpha*jnp.exp(-alpha*(k/kstar-1))
        return spectrum
    
    if ps == "BPL":
    # Broken Power Law
        spectrum = Ar * 1/((k/kstar)**(-alpha)+(k/kstar)**beta)
        return spectrum
    
    if ps == "DBPL":
    # Double BPL
        spectrum = Ar * 1/((k/kl)**-nl + (k/kl)**-nm + (kh/kl)**-nm * (k/kh)**-nh)
        return spectrum
        
    if ps == "USR":
    # Ultra Slow Roll
        x = k / kstar
        term1 = 1 - Pi0 * (28 * x**2 * (6255 - 2578 * x**2)) / (15 * (8757 + 1645 * x**2 + 153 * x**4))
        term2 = (Pi0**2) * (700 * x**4) / (9 * (175 + 35 * x**2 + 4 * x**4))
        spectrum = As*(term1 + term2)
        
        return spectrum
        
    if ps == "Mono":
        spectrum = Ar*ddg(jnp.log(k/kstar))
        
        return spectrum



# k_vals = jnp.logspace(-3, 3, n_k)

def _pl_nf(k, n_f):
    # True power-law running: f(k) = (k/k*)^n_f, so f^2(k) = (k/k*)^(2 n_f).
    # Always positive and increasing; f^2(k*) = 1.
    return (k / k_star) ** (2 * n_f)


def _log_nf(k, n_f):
    # OLD leading-log form f(k) = 1 + n_f ln(k/k*). NOT a power law: for n_f = 0.8
    # it vanishes at k ~ 0.29 k* and grows again below that. Kept only so the old
    # runs can be reproduced - do not use for the thesis results.
    term = 1 + n_f * jnp.log(k / k_star)
    return term * term


def _tanh_nf(k, n_f):
    f_tanh = jnp.tanh((k / k_star) ** n_f)          # single leg weight, f(k)
    return (f_tanh * f_tanh) / jnp.tanh(1.0)**2      # normalized f^2(k), so f^2(k*) = 1


_NF_FUNCS = {"pl": _pl_nf, "log": _log_nf, "tanh": _tanh_nf}

# This function stores the scale dependence coming from the fNL parameter.
# The input variable is the comoving wavenumber. Which template (log/tanh)
# is used is set by cfg.NFFORM in fnl_config.py - no more commenting and
# uncommenting a line by hand here.
nf_func = jit(_NF_FUNCS[nfform])

# %%

props = dict(boxstyle='square', facecolor='white', alpha=1)

def info(ps=psform, nff=nfform, nf = n_f):
    if ps == "lognormal" or ps == "Gaussian":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{nff}-nf form'.format(nff=nff),
        # r'$fNL = {fnl}$'.format(fnl = fnl),
        r'$\sigma = {sig}$'.format(sig = sigma),
        r'$A = {A}$'.format(A = Ar),
        # r'$nf = {nf}$'.format(nf = n_f)
        ))
        return textstr1
    
    if ps == "PL":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{nff}-nf form'.format(nff=nff),
        # r'$fNL = {fnl}$'.format(fnl = fnl),
        r'$A_r = {A}$'.format(A = Ar),
        r'$\alpha = {alpha}$'.format(alpha = alpha),
        # r'$nf = {nf}$'.format(nf = n_f)
        ))
        return textstr1
    
    if ps == "BPL":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{nff}-nf form'.format(nff=nff),
        # r'$fNL = {fnl}$'.format(fnl = fnl),
        # r'$nf = {nf}$'.format(nf = n_f),
        r'$A_r = {A}$'.format(A = Ar),
        r'$\alpha = {alpha}$'.format(alpha = alpha),
        r'$\beta = {beta}$'.format(beta = beta)))
        return textstr1
    
    if ps == "DBPL":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{nff}-nf form'.format(nff=nff),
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
        r'{nff}-nf form'.format(nff=nff),
        r'$fNL = {fnl}$'.format(fnl = fnl),
        r'$A_s = {As}$'.format(As = As),
        r'$\Pi_0 = {pi0}$'.format(pi0 = Pi0)
        ))
        return textstr1
    
    if ps == "Mono":
        textstr1 = '\n'.join((
        r'{ps}'.format(ps=ps),
        r'{nff}-nf form'.format(nff=nff),
        r'$fNL = {fnl}$'.format(fnl = fnl),
        r'$A_r = {Ar}$'.format(Ar = Ar),
        
        ))
        return textstr1
        
    
# %%


@jit
def jbar(s1, t1, s2, t2):
    term1 = 9/8 * (t1**2-1)*(t2**2-1)*(1-s1**2)*(1-s2**2)*(t1**2+s1**2-6)*(t2**2+s2**2-6)/((t1**2-s1**2)**3*(t2**2-s2**2)**3)

    term2 = ((t1**2+s1**2-6)*log(jnp.abs((t1**2-3)/(3-s1**2))+1e-6)-2*(t1**2-s1**2))*((t2**2+s2**2-6)*log(jnp.abs((t2**2-3)/(3-s2**2))+1e-6)-2*(t2**2-s2**2))
    
    term3 = pi**2*jnp.heaviside(t1-sqrt(3),0)*jnp.heaviside(t2-sqrt(3),0)*(t1**2+s1**2-6)*(t2**2+s2**2-6)

    return term1*(term2+term3)


#Testing whether to do abs on the log argument 
@jit
def jbarsquare(s, t):
    term1 = 9/8 * ((t**2-1)**2*(1-s**2)**2*(t**2 + s**2 - 6)**2)/(t**2-s**2)**6
    
    term2 = ((t**2+s**2-6)*log(jnp.abs((t**2-3)/(3-s**2)))-2*(t**2-s**2))**2
    
    term3 = pi**2*jnp.heaviside(t-sqrt(3),0)**2*(t**2+s**2-6)**2
    return term1*(term2+term3)



# ---------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------
def make_samples(num_samples, d, l_bounds, u_bounds, seed=42):
    """
    Scrambled Sobol points for variables ordered (s1, t1, s2, t2, ...).
    The s variables are sampled uniformly; the t (= a) variables are sampled
    uniformly in ln t, which puts many more points at small t where the
    integrand is concentrated. Returns the points, the Jacobian
    prod_i t_i (since dt = t d ln t) and the volume of the sampled region.
    Estimate of an integral:  mean(f(points) * jac) * volume.
    """
    raw = qmc.Sobol(d=d, scramble=True, seed=seed).random(num_samples)
    lo = np.array(l_bounds, dtype=float)
    hi = np.array(u_bounds, dtype=float)
    is_t = (np.arange(d) % 2) == 1
    lo_x = np.where(is_t, np.log(lo), lo)
    hi_x = np.where(is_t, np.log(hi), hi)
    x = lo_x + raw * (hi_x - lo_x)
    pts = np.where(is_t, np.exp(x), x)
    jac = np.prod(np.where(is_t, pts, 1.0), axis=1)
    volume = float(np.prod(hi_x - lo_x))
    return jnp.array(pts), jnp.array(jac), volume


# Angular integrals: evenly spaced (midpoint) points. For smooth periodic
# integrands this is far more accurate than the same number of random or
# Sobol points. 64 points in 1D; an 8 x 8 grid (64 points) in 2D.
N_PHI = 64
phi1_grid = jnp.array((np.arange(N_PHI) + 0.5) * 2 * np.pi / N_PHI)
_g = (np.arange(8) + 0.5) * 2 * np.pi / 8
phi2_grid = jnp.array(np.stack(np.meshgrid(_g, _g, indexing="ij"), -1).reshape(-1, 2))


#%%
print("Calculating Omega0...")

start = time.time()

@jit
def integrand_0(args, k): 
    s, t = args

    u = (t+s)/2
    v = (t-s)/2
    
    return  1/3 * (jbarsquare(s,t)/(u*v)**2)* power_spectrum(u*k)*power_spectrum(v*k)


num_samples=2**18
# s in [-1, 1]; t in [1, 500], sampled uniformly in ln t
l_bounds = [-1, 1]
u_bounds = [1, 500]
samples, jac, volume = make_samples(num_samples, 2, l_bounds, u_bounds, seed=42)


@jit
def OmegaGW0(k):
 
    # Evaluate the integrand
    intvals = vmap(lambda args: integrand_0(args, k))(samples)

    # Estimate the integral
    integral = jnp.mean(intvals * jac) * volume

    return integral


def batch_O0(k):
    def body(k):
        return OmegaGW0(k)
    return lax.map(body, k)

k_vals0 = jnp.logspace(kinit, kfin, n_k)


Omeg0_jax = batch_O0(k_vals0)
Omeg0_host = jax.device_get(Omeg0_jax)
Omeg0 = np.array(Omeg0_host)

end = time.time()
print("Calculation Time:", end-start)
# %%

print("Calculating sca dep Omega1...")

start = time.time()

@jit
def integrand_1(args, k):
    """Monte Carlo integrand for Omega_GW."""
    s1, t1, s2, t2 = args

    u1 = (t1 + s1) / 2
    v1 = (t1 - s1) / 2
    u2 = (t2 + s2) / 2
    v2 = (t2 - s2) / 2
    

    #The term "power_spectrum(v1*v2*k)" is assumed to be the purely Gaussian power spectrum in the convolution, so that it does not need to be multiplied by the scale-dependent factor
    return  16/(t1**2-s1**2)**2*16/(t2**2-s2**2)**2*(1/2 * jbarsquare(s1, t1)*
               power_spectrum(v1*v2*k)*nf_func(v1*v2*k, n_f)*power_spectrum(u1*k)*power_spectrum(v1*u2*k)* nf_func(v1*u2*k, n_f)) #Implemented the generic formula for the scale-dependent fNL on 27.06


@jit
def phi1_int(args, phi, k):
    s1, t1, s2, t2 = args

    u1 = (t1 + s1) / 2
    v1 = (t1 - s1) / 2
    u2 = (t2 + s2) / 2
    v2 = (t2 - s2) / 2
    
    y12 = cos(phi)/4 * sqrt((t1**2-1)*(t2**2-1)*(1-s1**2)*(1-s2**2))+1/4*(1-s1*t1)*(1-s2*t2)
    # Rounding can make this very slightly negative; such samples are dropped
    # instead of producing NaN (which would spoil the whole average).
    arg12 = v1**2 + v2**2 - y12
    ok = arg12 > 0
    w12 = sqrt(jnp.where(ok, arg12, 1.0))
    
    val = (1 / (2 * pi)) * cos(2 * phi) * jbar(s1, t1, s2, t2) * ((power_spectrum(v2*k)*nf_func(v2*k, n_f))/v2**3 * (power_spectrum(w12*k)*nf_func(w12*k, n_f))/w12**3*
        ((power_spectrum(u2*k)/u2**3) + (power_spectrum(u1*k) / u1**3)))     #Implemented the generic formula for the scale-dependent fNL on 27.06
    return jnp.where(ok, val, 0.0)


phisamples = phi1_grid

volumep = jnp.prod(jnp.array([2*pi]))

@jit
def int_test(args, k):
    s1, t1, s2, t2 = args

    
    I_phi = jnp.mean(vmap(lambda phi: phi1_int(args, phi, k))(phisamples))*volumep
    return 16/(t1**2-s1**2)**2*16/(t2**2-s2**2)**2*(I_phi)


num_samples=2**20
l_bounds = [-1, 1, -1, 1]
u_bounds = [1, 100, 1, 100]
samples, jac, volume = make_samples(num_samples, 4, l_bounds, u_bounds, seed=42)


@jit
def OmegaGW1(k):

    
    int1vals = vmap(lambda args: integrand_1(args, k))(samples)
    phiintvals = vmap(lambda args: int_test(args,k))(samples)


    integral =  2/3 * fnl**2 * (jnp.mean(int1vals * jac) + jnp.mean(phiintvals * jac))*volume 

    
    return (integral)

def batch_O1(k):
    def body(k):
        return OmegaGW1(k)
    return lax.map(body, k)





# k_vals1 = jnp.logspace(kinit, kfin, n_k)

Omeg1_jax = batch_O1(k_vals0)
Omeg1_host = jax.device_get(Omeg1_jax)
Omeg1 = np.array(Omeg1_host)

mid = time.time()
print("Calculation Time:", mid-start)

# %%

print("Calculating sca dep Omega2...")

start = time.time()

@jit
def integrand_2(args, k):
    s1, t1, s2, t2, s3, t3 = args

    u1 = (t1 + s1) / 2
    v1 = (t1 - s1) / 2
    
    u2 = (t2 + s2) / 2
    v2 = (t2 - s2) / 2
    
    u3 = (t3 + s3) / 2
    v3 = (t3 - s3) / 2
    

    return 16/(t1**2-s1**2)**2*16/(t2**2-s2**2)**2*16/(t3**2-s3**2)**2* (1/2 * jbarsquare(s1, t1)*
               (power_spectrum(v1*v2*k)* nf_func(v1*v2*k, n_f))*(power_spectrum(v1*u2*k)* nf_func(v1*u2*k, n_f))*(power_spectrum(u1*v3*k)* nf_func(u1*v3*k, n_f))*(power_spectrum(u1*u3*k)* nf_func(u1*u3*k, n_f)))    #Implemented the generic formula for the scale-dependent fNL on 27.06


@jit
def phi2_int(args, phi, k):
    s1, t1, s2, t2, s3, t3 = args
    phi12, phi23 = phi
    v1 = (t1 - s1) / 2
    
    v2 = (t2 - s2) / 2
    
    u3 = (t3 + s3) / 2
    v3 = (t3 - s3) / 2
    
    y12 = cos(phi12)/4 * sqrt((t1**2-1)*(t2**2-1)*(1-s1**2)*(1-s2**2))+1/4*(1-s1*t1)*(1-s2*t2)
    
    y23 = cos(phi23)/4 * sqrt((t2**2-1)*(t3**2-1)*(1-s2**2)*(1-s3**2))+1/4*(1-s2*t2)*(1-s3*t3)
    arg23 = v2**2 + v3**2 - y23
    
    phi13 = pi - (phi12 + phi23)#phi13 = phi12+ phi23 #CHECK THAT THIS IS WHAT PHI IS
    y13 = cos(phi13)/4 * sqrt((t1**2-1)*(t3**2-1)*(1-s1**2)*(1-s3**2)) + 1/4*(1-s1*t1)*(1-s3*t3)
    arg13 = v1**2 + v3**2 - y13
    arg123 = v1**2 + v2**2 + v3**2 + y12 - y13 - y23
    # drop samples where rounding makes an argument non-positive (avoids NaN)
    ok = (arg23 > 0) & (arg13 > 0) & (arg123 > 0)
    w23 = sqrt(jnp.where(ok, arg23, 1.0))
    w13 = sqrt(jnp.where(ok, arg13, 1.0))
    w123 = sqrt(jnp.where(ok, arg123, 1.0))
 
    val = (1 / (4 * pi**2))  * cos(2 * phi12) * jbar(s1, t1, s2, t2) * ((power_spectrum(u3*k)* nf_func(u3*k, n_f))/u3**3 * (power_spectrum(w13*k)* nf_func(w13*k, n_f))/w13**3*(power_spectrum(w23*k)* nf_func(w23*k, n_f))/w23**3*      #Implemented the generic formula for the scale-dependent fNL on 27.06
            (((power_spectrum(v3*k)* nf_func(v3*k, n_f))/v3**3) + ((power_spectrum(w123*k)* nf_func(w123*k, n_f)) / w123**3)))
    return jnp.where(ok, val, 0.0)


phisamples = phi2_grid
volumep = (2*pi)**2

@jit
def phi2(args, k):
    s1, t1, s2, t2, s3, t3 = args
    
    I_phi = jnp.mean(vmap(lambda phi: phi2_int(args, phi, k))(phisamples))*volumep
    return 16/(t1**2-s1**2)**2*16/(t2**2-s2**2)**2*16/(t3**2-s3**2)**2* I_phi

num_samples=2**20
l_bounds = [-1, 1, -1, 1, -1, 1]
u_bounds = [1, 100, 1, 100, 1, 100]
samples, jac, volume = make_samples(num_samples, 6, l_bounds, u_bounds, seed=42)

@jit
def OmegaGW2(k):
    
    intvals = vmap(lambda args: integrand_2(args, k))(samples)
    phiintvals = vmap(lambda args: phi2(args,k))(samples)


    
    integral = 1/6 * fnl**4 * (jnp.mean(intvals * jac) + jnp.mean(phiintvals * jac))*volume #1.6e-5 * 
    # print("int1", jnp.mean(int1vals), "phiint", jnp.mean(phiintvals))
    return (integral)


def batch_O2(k):
    def body(k):
        return OmegaGW2(k)
    return lax.map(body, k)

# k_vals2 = jnp.logspace(kinit, kfin, n_k)

Omeg2_jax = batch_O2(k_vals0)
Omeg2_host = jax.device_get(Omeg2_jax)
Omeg2 = np.array(Omeg2_host)



END = time.time()-start
print("Calculation Time:", END)

# %%

# ---------------------------------------------------------------------
# This saves Omega_GW,c(k) - the RAW radiation-era quantity the QMC
# integrals above compute, footnote-4's right-hand side before the
# redshift factor. It is intentionally NOT redshifted to today's
# Omega_GW,0
#

OmegaGW = Omeg0+Omeg1+Omeg2

Ogwmask = mask_ohm(k_vals0, Omeg0, Omeg1, Omeg2)

filepath = cfg.data_path(sca_dep=True, nfform=nfform, psform=psform)
np.save(filepath, Ogwmask)

import json
with open(filepath.replace(".npy", "_settings.json"), "w") as _f:
    json.dump({"psform": psform, "nfform": nfform, "fnl": fnl, "n_f": n_f, "n_k": int(n_k),
               "k_range": [kinit, kfin], "params": _p, "x64": USE_X64,
               "sampling": "Sobol, t uniform in ln t; angles on midpoint grid"}, _f, indent=1)

# %%

plt.figure(figsize=(6, 4))
# k_vals, Omega0 = np.array(data).T
# plt.loglog(Ogwmask[:,0], Ogwmask[:,1], linestyle='-', color='black')
plt.loglog(k_vals0, OmegaGW, linestyle='-', color='black')

plt.xscale('log')
plt.xlabel(r'$k/k_*$', fontsize=14)
plt.ylabel(r'$\Omega_{GW}$', fontsize=14)
# plt.xlim(1e0,1e1)
# plt.xlim(2e-4, 1e1)
# plt.ylim(1e-20, 1e-5)
plt.text(0.25,0.15, info(), ha='center', fontsize=txt, bbox = props, transform=plt.gcf().transFigure)
plt.grid(which='both', linestyle='--', linewidth=0.5)
# plt.savefig(cfg.plot_path("OmegGW", nfform=nfform, psform=psform), bbox_inches='tight')

plt.show()




# %%

print("Calculating non sca dep Omega0...")

start = time.time()

@jit
def integrand_0ns(args, k): 
    s, t = args

    u = (t+s)/2
    v = (t-s)/2
    
    return  1/3 * (jbarsquare(s,t)/(u*v)**2)* power_spectrum(u*k)*power_spectrum(v*k)


#This uses sort of QMC/jax however jax.random.uniform is a stratified sampler
#rather than a true QMC sampler. 
# Use Sobol low-discrepancy QMC sampler
num_samples=2**18
# s in [-1, 1]; t in [1, 500], sampled uniformly in ln t
l_bounds = [-1, 1]
u_bounds = [1, 500]
samples, jac, volume = make_samples(num_samples, 2, l_bounds, u_bounds, seed=42)

@jit
def OmegaGW0ns(k):
 
    # Evaluate the integrand
    intvals = vmap(lambda args: integrand_0ns(args, k))(samples)

    # Estimate the integral
    integral = jnp.mean(intvals * jac) * volume

    return integral


def batch_O0ns(k):
    def body(k):
        return OmegaGW0ns(k)
    return lax.map(body, k)

k_vals0 = np.logspace(kinit, kfin, n_k)


Omeg0_jaxns = batch_O0ns(k_vals0)
Omeg0_hostns = jax.device_get(Omeg0_jaxns)
Omeg0ns = np.array(Omeg0_hostns)

end = time.time()
print("Calculation Time:", end-start)
#%%

print("Calculating non sca dep Omega1...")

start = time.time()

@jit
def integrand_1ns(args, k):
    """Monte Carlo integrand for Omega_GW."""
    s1, t1, s2, t2 = args

    u1 = (t1 + s1) / 2
    v1 = (t1 - s1) / 2
    u2 = (t2 + s2) / 2
    v2 = (t2 - s2) / 2
    
    
    return  16/(t1**2-s1**2)**2*16/(t2**2-s2**2)**2*(1/2 * jbarsquare(s1, t1)*
               power_spectrum(v1*v2*k)*power_spectrum(u1*k)*power_spectrum(v1*u2*k))


@jit
def phi1_intns(args, phi, k):
    s1, t1, s2, t2 = args

    u1 = (t1 + s1) / 2
    v1 = (t1 - s1) / 2
    u2 = (t2 + s2) / 2
    v2 = (t2 - s2) / 2
    
    y12 = cos(phi)/4 * sqrt((t1**2-1)*(t2**2-1)*(1-s1**2)*(1-s2**2))+1/4*(1-s1*t1)*(1-s2*t2)
    arg12 = v1**2 + v2**2 - y12
    ok = arg12 > 0
    w12 = sqrt(jnp.where(ok, arg12, 1.0))
    
    val = (1 / (2 * pi)) * cos(2 * phi) * jbar(s1, t1, s2, t2) * (power_spectrum(v2*k)/v2**3 * power_spectrum(w12*k)/w12**3*
        ((power_spectrum(u2*k)/u2**3) + (power_spectrum(u1*k) / u1**3)))
    return jnp.where(ok, val, 0.0)



phisamples = phi1_grid

volumep = jnp.prod(jnp.array([2*pi]))

@jit
def phi1_integration_ns(args, k):
    s1, t1, s2, t2 = args

    
    I_phi = jnp.mean(vmap(lambda phi: phi1_intns(args, phi, k))(phisamples))*volumep
    return 16/(t1**2-s1**2)**2*16/(t2**2-s2**2)**2*( I_phi)


num_samples=2**20
l_bounds = [-1, 1, -1, 1]
u_bounds = [1, 100, 1, 100]
samples, jac, volume = make_samples(num_samples, 4, l_bounds, u_bounds, seed=42)

@jit
def OmegaGW1ns(k):
    int1vals = vmap(lambda args: integrand_1ns(args, k))(samples)
    phiintvals = vmap(lambda args: phi1_integration_ns(args,k))(samples)
    integral =  2/3 *fnl**2 * (jnp.mean(int1vals * jac) + jnp.mean(phiintvals * jac))*volume 


    return (integral)

def batch_O1ns(k):
    def body(k):
        return OmegaGW1ns(k)
    return lax.map(body, k)





k_vals1 = jnp.logspace(kinit, kfin, n_k)
Omeg1_jaxns = batch_O1ns(k_vals1)

Omeg1_hostns = jax.device_get(Omeg1_jaxns)

# now convert to NumPy for plotting
Omeg1ns = np.array(Omeg1_hostns)

mid = time.time()
print("Calculation Time:", mid-start)


#%%
print("Calculating non sca dep Omega2...")

start = time.time()

@jit
def integrand_2ns(args, k):
    s1, t1, s2, t2, s3, t3 = args

    u1 = (t1 + s1) / 2
    v1 = (t1 - s1) / 2
    
    u2 = (t2 + s2) / 2
    v2 = (t2 - s2) / 2
    
    u3 = (t3 + s3) / 2
    v3 = (t3 - s3) / 2
    
    return 16/(t1**2-s1**2)**2*16/(t2**2-s2**2)**2*16/(t3**2-s3**2)**2* (1/2 * jbarsquare(s1, t1)*
               power_spectrum(v1*v2*k)*power_spectrum(v1*u2*k)*power_spectrum(u1*v3*k)*power_spectrum(u1*u3*k))


@jit
def phi2_intns(args, phi, k):
    s1, t1, s2, t2, s3, t3 = args
    phi12, phi23 = phi
    v1 = (t1 - s1) / 2
    
    v2 = (t2 - s2) / 2
    
    u3 = (t3 + s3) / 2
    v3 = (t3 - s3) / 2
    
    y12 = cos(phi12)/4 * sqrt((t1**2-1)*(t2**2-1)*(1-s1**2)*(1-s2**2))+1/4*(1-s1*t1)*(1-s2*t2)
    
    y23 = cos(phi23)/4 * sqrt((t2**2-1)*(t3**2-1)*(1-s2**2)*(1-s3**2))+1/4*(1-s2*t2)*(1-s3*t3)
    arg23 = v2**2 + v3**2 - y23
    
    phi13 = np.pi - (phi12 + phi23)#phi13 = phi12+ phi23 #CHECK THAT THIS IS WHAT PHI IS
    y13 = cos(phi13)/4 * sqrt((t1**2-1)*(t3**2-1)*(1-s1**2)*(1-s3**2)) + 1/4*(1-s1*t1)*(1-s3*t3)
    arg13 = v1**2 + v3**2 - y13
    arg123 = v1**2 + v2**2 + v3**2 + y12 - y13 - y23
    # drop samples where rounding makes an argument non-positive (avoids NaN)
    ok = (arg23 > 0) & (arg13 > 0) & (arg123 > 0)
    w23 = sqrt(jnp.where(ok, arg23, 1.0))
    w13 = sqrt(jnp.where(ok, arg13, 1.0))
    w123 = sqrt(jnp.where(ok, arg123, 1.0))
    
    val = (1 / (4 * pi**2))  * cos(2 * phi12) * jbar(s1, t1, s2, t2) * (power_spectrum(u3*k)/u3**3 * power_spectrum(w13*k)/w13**3*
            power_spectrum(w23*k)/w23**3*((power_spectrum(v3*k)/v3**3) + (power_spectrum(w123*k) / w123**3)))
    return jnp.where(ok, val, 0.0)


phisamples = phi2_grid
volumep = (2*pi)**2

@jit
def phi2ns(args, k):
    s1, t1, s2, t2, s3, t3 = args
    
    I_phi = jnp.mean(vmap(lambda phi: phi2_intns(args, phi, k))(phisamples))*volumep
    return 16/(t1**2-s1**2)**2*16/(t2**2-s2**2)**2*16/(t3**2-s3**2)**2* I_phi

num_samples=2**20
l_bounds = [-1, 1, -1, 1, -1, 1]
u_bounds = [1, 100, 1, 100, 1, 100]
samples, jac, volume = make_samples(num_samples, 6, l_bounds, u_bounds, seed=42)
@jit
def OmegaGW2ns(k):
    
    intvals = vmap(lambda args: integrand_2ns(args, k))(samples)
    phiintvals = vmap(lambda args: phi2ns(args,k))(samples)


    
    integral = 1/6 *fnl**4 * (jnp.mean(intvals * jac) + jnp.mean(phiintvals * jac))*volume 
    return (integral)


def batch_O2(k):
    def body(k):
        return OmegaGW2ns(k)
    return lax.map(body, k)

k_vals2 = jnp.logspace(kinit, kfin, n_k)

Omeg2_jaxns = batch_O2(k_vals2)
Omeg2_hostns = jax.device_get(Omeg2_jaxns)
Omeg2ns = np.array(Omeg2_hostns)


END = time.time()-start
print("Calculation Time:", END)
#%%

# Same as the scale-dependent save above: keep this as the raw
# Omega_GW,c(k), NOT redshifted here - see the comment above the
# scale-dependent save block for why. Compare_Plots.py applies
# cosmo_redshift.redshift_factor_from_frequency() once it knows which
# physical band (fstarl or fstarp) it's actually plotting.
OmegaGWns = Omeg0ns+Omeg1ns+Omeg2ns

Ogwmaskns = mask_ohm(k_vals2, Omeg0ns, Omeg1ns, Omeg2ns)
# Ogwmaskns1 = np.vstack((Ogwmaskns[:,0], np.nansum([Ogwmaskns[:,2], Ogwmaskns[:,3], Ogwmaskns[:,4]], axis=0))).T
filepath = cfg.data_path(sca_dep=False, nfform=nfform, psform=psform)
np.save(filepath, Ogwmaskns)

import json
with open(filepath.replace(".npy", "_settings.json"), "w") as _f:
    json.dump({"psform": psform, "nfform": nfform, "fnl": fnl, "n_f": n_f, "n_k": int(n_k),
               "k_range": [kinit, kfin], "params": _p, "x64": USE_X64,
               "sampling": "Sobol, t uniform in ln t; angles on midpoint grid"}, _f, indent=1)


# om15 = Ogwmaskns


#%%
plt.figure(figsize=(6, 4))
# k_vals, Omega0 = np.array(data).T
plt.loglog(Ogwmaskns[:,0], Ogwmaskns[:,1], linestyle='-', color='black')
# plt.loglog(om15[:,0], om15[:,1], linestyle='-', color='black', label = "15")

# plt.loglog(om100[:,0], om100[:,1], linestyle='-', color='red', label = "100")
# plt.loglog(Ogwmaskns1[:,0], Ogwmaskns1[:,1], linestyle='-', color='black')

plt.loglog(Ogwmask[:,0], Ogwmask[:,1], linestyle='-', color='red')

# plt.loglog(k_vals2, OmegaGWns, linestyle='-', color='black')
# plt.legend()
plt.xscale('log')
plt.xlabel(r'$k/k_*$', fontsize=14)
plt.ylabel(r'$\Omega_{GW}$', fontsize=14)
# plt.xlim(1e0,1e1)
# plt.xlim(3, 1e1)
plt.ylim(1e-11, 1e-5)
# plt.text(0.25,0.15, info(), ha='center', fontsize=txt, bbox = props, transform=plt.gcf().transFigure)
plt.grid(which='both', linestyle='--', linewidth=0.5)
# Save the plot
# plt.savefig(cfg.plot_path("OmegGWns", nfform=nfform, psform=psform), bbox_inches='tight')

plt.show()