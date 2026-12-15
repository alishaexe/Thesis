import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from getdist import plots, MCSamples
import warnings
warnings.filterwarnings("ignore")   # sin(2 pi f L) zeros and huge ET noise at low f give harmless overflow warnings

# =====================================================================
#  SETTINGS
# =====================================================================
OUTDIR    = "/Users/alisha/Documents/LISA_ET/Fisher graphs/"
SAVE      = True      # save the corner plots
SHOW      = True     # show plots interactively
NSAMP     = int(1e6)  # samples drawn from each Fisher Gaussian for GetDist

# Broad Gaussian priors (1-sigma widths), used ONLY when the data alone leave
# some parameters completely unconstrained (degenerate Fisher matrix).
# Those parameters then show the prior width in the plot: state this in the caption.
PRIOR_WIDTH = {"nT": 50, "n1": 50, "n2": 50, "s": 50, "rho": 50}

yr   = 365*24*60*60
T    = 3*yr
FAC  = 2              # SNR^2 = FAC * T * int (Omega/Omega_n)^2 df  -- use the SAME value in SNR.py
H0   = 100*0.67e3/3.086e22
pi   = np.pi
c    = 3e8
L    = 25/3
P    = 15
A    = 3

# =====================================================================
#  NOISE CURVES
# =====================================================================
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

DETECTORS = {"LISA": Ohms, "ET": sigp}

# =====================================================================
#  SPECTRA  (first parameter is always the amplitude Omega_star)
# =====================================================================
def power_law(f0):
    return lambda f, om, nt: om*(f/f0)**nt

def broken_pl(f0):
    return lambda f, om, n1, n2, s: om*(f/f0)**n1*(0.5*(f/f0)**s+0.5)**((n2-n1)/s)

def log_normal(f0):   # log10: rho is the width in decades
    return lambda f, om, rho: om*np.exp(-np.log10(f/f0)**2/(2*rho**2))

# name: (model, fiducial values, parameter names, LaTeX labels, f_star, file tag, colour)
SCENARIOS = {
    "CS1":  (power_law(0.02),  [4e-13, -0.1],            ["Om","nT"],             [r"\Omega_\star", r"n_T"],                  0.02, "CS1",  "green"),
    "CS2":  (broken_pl(2),     [2.5e-12, -0.1, -0.5, 3], ["Om","n1","n2","s"],    [r"\Omega_\star", r"n_1", r"n_2", r"\sigma"], 2,    "CS2",  "darkblue"),
    "PT1":  (broken_pl(0.04),  [1e-10, 3, -1, 7.2],      ["Om","n1","n2","s"],    [r"\Omega_\star", r"n_1", r"n_2", r"\sigma"], 0.04, "PT1",  "green"),
    "PT2":  (broken_pl(0.2),   [1e-8, 2.4, -2.4, 1.2],   ["Om","n1","n2","s"],    [r"\Omega_\star", r"n_1", r"n_2", r"\sigma"], 0.2,  "PT2",  "darkblue"),
    "Inf1": (log_normal(0.2),  [3e-10, 0.45],            ["Om","rho"],            [r"\Omega_\star", r"\rho"],                  0.2,  "LNS1", "green"),
    "Inf2": (log_normal(0.25), [7e-13, 1.6],             ["Om","rho"],            [r"\Omega_\star", r"\rho"],                  0.25, "LNS2", "darkblue"),
}

# =====================================================================
#  INTEGRATION AND FISHER MATRIX
# =====================================================================
EDGES = np.logspace(-5, np.log10(445), 40)   # integrate in ln f over many bands

def qlog(g):
    """int g(f) df over [1e-5, 445] Hz, done in ln f, band by band."""
    return sum(quad(lambda u: np.nan_to_num(g(np.exp(u)))*np.exp(u),
                    np.log(a), np.log(b), limit=200)[0]
               for a, b in zip(EDGES[:-1], EDGES[1:]))

def snr(model, theta, noise):
    return np.sqrt(FAC*T*qlog(lambda f: model(f, *theta)**2/noise(f)**2))

def fisher_lnamp(model, theta, noise):
    """Fisher matrix in (ln Omega_star, other params): well conditioned.
       Derivatives by central differences of ln Omega."""
    theta = np.array(theta, float)
    k = len(theta)
    p = theta.copy(); p[0] = np.log(theta[0])             # work with ln Omega_star
    def lnO(f, pp):
        q = pp.copy(); q[0] = np.exp(pp[0])
        return np.log(model(f, *q))
    def dlnO(i):
        h = 1e-5*max(abs(p[i]), 1e-2)
        def g(f):
            pp, pm = p.copy(), p.copy(); pp[i] += h; pm[i] -= h
            return (lnO(f, pp) - lnO(f, pm))/(2*h)
        return g
    d = [dlnO(i) for i in range(k)]
    w = lambda f: model(f, *theta)**2/noise(f)**2          # SNR^2 integrand
    F = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            F[i, j] = F[j, i] = FAC*T*qlog(lambda f: w(f)*d[i](f)*d[j](f))
    return F

def is_degenerate(F_ln):
    eig = np.linalg.eigvalsh(F_ln)
    return not (eig.min() > 0 and eig.max()/eig.min() < 1e12)

def covariance(F_ln, theta, names):
    """Invert, convert ln Omega_star back to Omega_star.
       If the data-only Fisher matrix is degenerate, add a broad Gaussian prior
       on the shape parameters (PRIOR_WIDTH) so the matrix can be inverted."""
    D = np.diag([theta[0]] + [1.0]*(len(theta)-1))
    if not is_degenerate(F_ln):
        return D @ np.linalg.inv(F_ln) @ D, []

    def with_prior(scale):
        F_use = F_ln.copy()
        for i, nm in enumerate(names):
            if nm in PRIOR_WIDTH:
                F_use[i, i] += 1/(scale*PRIOR_WIDTH[nm])**2
        return D @ np.linalg.inv(F_use) @ D

    C  = with_prior(1)
    C10 = with_prior(10)                      # same prior, 10x wider
    # a parameter is unconstrained if its error grows when the prior is loosened
    ratio = np.sqrt(np.diag(C10)/np.diag(C))
    unconstrained = [nm for nm, r in zip(names, ratio) if r > 2]
    return C, unconstrained

# =====================================================================
#  PLOTTING
# =====================================================================
props = dict(boxstyle='square', facecolor='white', alpha=1)

def legend_text(det, name, theta, labels, fstar):
    lines = [f"{det} {name}"]
    for lab, val in zip(labels, theta):
        lines.append(rf"${lab} = {val:g}$")
    lines.append(rf"$f_\star = {fstar:g}$")
    return "\n".join(lines)

def corner(det, name, cov, theta, names, labels, fstar, tag, colour):
    samps = np.random.multivariate_normal(theta, cov, size=NSAMP)
    positive = {nm: (0, None) for nm in names if nm in ("Om", "s", "rho")}   # physical bounds
    s = MCSamples(samples=samps, names=names, labels=labels, label=name, ranges=positive)
    g = plots.get_subplot_plotter(subplot_size=6)
    g.settings.axes_fontsize   = 35
    g.settings.axes_labelsize  = 40
    g.settings.legend_fontsize = 35
    g.triangle_plot([s], contour_colors=[colour], filled=True,
                    markers=dict(zip(names, theta)), title_limit=1)
    plt.text(0.72, 0.65, legend_text(det, name, theta, labels, fstar), ha='center',
             fontsize=40, bbox=props, transform=plt.gcf().transFigure)
    if SAVE:
        dtag = {"LISA": "LISA", "ET": "ET", "LISA+ET": "Comb"}[det]
        plt.savefig(f"{OUTDIR}FISHER_{dtag}_{tag}.png", bbox_inches='tight')
    plt.show() if SHOW else plt.close('all')

# =====================================================================
#  RUN
# =====================================================================
results = {}
for name, (model, theta, names, labels, fstar, tag, colour) in SCENARIOS.items():
    theta = np.array(theta, float)
    F = {det: fisher_lnamp(model, theta, N) for det, N in DETECTORS.items()}
    F["LISA+ET"] = F["LISA"] + F["ET"]
    s = {det: snr(model, theta, N) for det, N in DETECTORS.items()}
    s["LISA+ET"] = np.hypot(s["LISA"], s["ET"])

    print("="*70)
    print(name)
    for det in ["LISA", "ET", "LISA+ET"]:
        cov, unconstrained = covariance(F[det], theta, names)
        err = np.sqrt(np.diag(cov))
        rel = ", ".join(f"{nm}: " + ("unconstrained" if nm in unconstrained else f"{100*e/abs(t):.3g}%")
                        for nm, e, t in zip(names, err, theta))
        flag = (f"   <-- degenerate: {', '.join(unconstrained)} fixed only by the prior"
                if unconstrained else "")
        print(f"  {det:8s} SNR = {s[det]:8.3g}   {rel}{flag}")
        results[(name, det)] = dict(snr=s[det], cov=cov, err=err, unconstrained=unconstrained)
        corner(det, name, cov, theta, names, labels, fstar, tag, colour)

# =====================================================================
#  EFFECTIVE LEVER ARM FOR CS1 (pure power law: sigma(nT) = 1/(SNR*Delta))
# =====================================================================
print("="*70)
print("CS1 effective lever arm")
model, theta = SCENARIOS["CS1"][0], SCENARIOS["CS1"][1]
for det, noises in [("LISA", [Ohms]), ("ET", [sigp]), ("LISA+ET", [Ohms, sigp])]:
    w  = lambda f: sum(model(f, *theta)**2/N(f)**2 for N in noises)
    I0 = qlog(w)
    I1 = qlog(lambda f: w(f)*np.log(f))
    I2 = qlog(lambda f: w(f)*np.log(f)**2)
    Delta = np.sqrt(I2/I0 - (I1/I0)**2)
    S = np.sqrt(FAC*T*I0)
    print(f"  {det:8s} Delta = {Delta/np.log(10):.3f} decades, SNR = {S:.3g}, "
          f"sigma(nT) = 1/(SNR*Delta) = {1/(S*Delta):.4f}")
