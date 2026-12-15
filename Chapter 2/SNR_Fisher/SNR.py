import numpy as np
from scipy.integrate import quad
import warnings
warnings.filterwarnings("ignore")   # harmless overflow warnings from the noise curves

#%% Constants -- keep these identical to fisher_all.py
yr  = 365*24*60*60
T   = 3*yr
FAC = 2              # SNR^2 = FAC * T * int (Omega/Omega_n)^2 df  (same as the Fisher script)
H0  = 100*0.67e3/3.086e22
pi  = np.pi
c   = 3e8
L   = 25/3
P   = 15
A   = 3

#%% Noise curves
def P_acc(f):
    return A**2*(1e-15)**2*(1+(0.4e-3/f)**2)*(1+(f/8e-3)**4)*(2*pi*f)**(-4)*(2*pi*f/c)**2

def P_ims(f):
    return P**2*(1e-12)**2*(1+(2e-3/f)**4)*(2*pi*f/c)**2

def N_xx(f):
    con = 2*pi*f*L
    return 16*np.sin(con)**2*((3+np.cos(2*con))*P_acc(f)+P_ims(f))

def R_XX(f):
    con = 2*pi*f*L
    return 16*np.sin(con)**2*con**2*3/10/(1+0.6*con**2)

def Ohms(f):        # LISA nominal sensitivity in Omega units
    return 4*pi**2/(3*H0**2)*f**3*(1/np.sqrt(2))*N_xx(f)/R_XX(f)

def sigp(f):        # ET nominal sensitivity in Omega units
    t1 = (9*f**(-30) + 5.5e-6*f**(-4.5) + 0.28e-11*f**3.2)*(0.5-0.5*np.tanh(0.06*(f-42)))
    t2 = (1e-13*f**1.9 + 20e-13*f**2.8)*0.5*np.tanh(0.06*(f-42))
    t3 = 1-0.475*np.exp(-((f-25)**2)/50)
    t4 = 1-5e-4*np.exp(-((f-20)**2)/100)
    t5 = 1-0.2*np.exp(-(((f-47)**2)**0.85)/100)
    t6 = 1-0.12*np.exp(-(((f-50)**2)**0.7)/100)-0.2*np.exp(-((f-45)**2)/250)+0.15*np.exp(-((f-85)**2)/400)
    return 0.816**2*0.88*(t1+t2)*t3*t4*t5*t6

#%% Signals -- same definitions and benchmark values as fisher_all.py
def bpl(f, om, n1, n2, s, f0):
    return om*(f/f0)**n1*(0.5*(f/f0)**s+0.5)**((n2-n1)/s)

def PT1(f):  return bpl(f, 1e-10, 3, -1, 7.2, 0.04)
def PT2(f):  return bpl(f, 1e-8, 2.4, -2.4, 1.2, 0.2)
def CS1(f):  return 4e-13*(f/0.02)**(-0.1)
def CS2(f):  return bpl(f, 2.5e-12, -0.1, -0.5, 3, 2)
def Inf1(f): return 3e-10*np.exp(-np.log10(f/0.2)**2/(2*0.45**2))    # log10: rho in decades
def Inf2(f): return 7e-13*np.exp(-np.log10(f/0.25)**2/(2*1.6**2))

#%% Integration in ln f, split into bands
EDGES = np.logspace(-5, np.log10(445), 40)

def qlog(g):
    return sum(quad(lambda u: np.nan_to_num(g(np.exp(u)))*np.exp(u),
                    np.log(a), np.log(b), limit=200)[0]
               for a, b in zip(EDGES[:-1], EDGES[1:]))

def SNR(sig, noise):
    return np.sqrt(FAC*T*qlog(lambda f: sig(f)**2/noise(f)**2))

#%% Results
for name, sig in [("PT1", PT1), ("PT2", PT2), ("CS1", CS1), ("CS2", CS2),
                  ("Inf1", Inf1), ("Inf2", Inf2)]:
    sL = SNR(sig, Ohms)
    sE = SNR(sig, sigp)
    print("=========================================================")
    print(f"{name} case LISA     {sL:.4g}")
    print(f"{name} case ET       {sE:.4g}")
    print(f"{name} case LISA+ET  {np.hypot(sL, sE):.4g}")
