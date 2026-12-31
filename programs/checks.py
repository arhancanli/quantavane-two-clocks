"""Floating-point tests for the paper "Fast and slow clocks in anisotropic quantum cosmology: what holds for every boundary
condition". They are tests of formulas and pictures of the theorems, not proofs. Python 3.9 or newer with numpy.

Bianchi I with a scalar field and a perfect fluid, Lambda = 0, in one mode of the shape. Both clocks lead to
    -u'' = (om^2 + lam e^{s a}) u ,   a = log(V)/3 ,   solutions J_{+-i sigma}(z), sigma = 2 om/s, z = (2/s) sqrt(lam) e^{s a/2}.
Clock phi: lam = mu = 1 is fixed (the fluid momentum) and om^2 = k^2 + h^2, h = momentum of the clock.
Clock T:   om is fixed and lam > 0 is the momentum of the clock.
With mu = 12 Lambda and s = 6 the first equation is the case of a cosmological constant."""
import numpy as np

bad = []


def check(name, ok, info=""):
    print(("ok      " if ok else "FAILED  ") + name + (("   [" + info + "]") if info else ""))
    if not ok:
        bad.append(name)


def control(name, wrong_statement_holds, info=""):
    """A false statement: the test must reject it."""
    check("control: " + name + " is rejected", not wrong_statement_holds, info)


# ---------- Bessel functions of imaginary order ----------
LANCZOS = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
           12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]


def gamma1(x):
    """Gamma(1+x) for complex x with real part >= 0 (Lanczos)."""
    x = np.asarray(x, complex)
    t = x + 7.5
    y = LANCZOS[0] + sum(c / (x + i) for i, c in enumerate(LANCZOS) if i > 0)
    return np.sqrt(2 * np.pi) * t ** (x + 0.5) * np.exp(-t) * y


def J_series(sig, z):
    t = np.exp(1j * sig * np.log(z / 2)) / gamma1(1j * sig)
    tot, m, q = t.copy(), 0, -z * z / 4
    while m < 400:
        m += 1
        t = t * q / (m * (m + 1j * sig))
        tot += t
        if np.max(np.abs(t)) < 1e-17:
            break
    return tot


def J_asym(sig, z):
    e = np.exp(1j * (z - np.pi / 4))
    c = np.ones(np.broadcast(sig, z).shape, complex)
    s1, s2 = c.copy(), c.copy()
    for k in range(1, 19):
        c = c * (-4 * sig ** 2 - (2 * k - 1) ** 2) / (8 * k * z)
        s1 += 1j ** k * c
        s2 += (-1j) ** k * c
    f = np.sqrt(2 / (np.pi * z))
    return 0.5 * f * (np.exp(np.pi * sig / 2) * e * s1 + np.exp(-np.pi * sig / 2) * np.conj(e) * s2)


def J(sig, z, cut=14.0):
    """J_{i sig}(z), sig and z arrays of the same shape. J_{-i sig}(z) is the complex conjugate."""
    sig, z = np.broadcast_arrays(np.asarray(sig, float), np.asarray(z, float))
    out = np.empty(z.shape, complex)
    m = z <= cut
    if m.any():
        out[m] = J_series(sig[m], z[m])
    if (~m).any():
        out[~m] = J_asym(sig[~m], z[~m])
    return out


def trap(y, x):
    return np.sum((y[..., 1:] + y[..., :-1]) * np.diff(x), axis=-1) / 2


# ---------- 1. the two phases ----------
sg = np.array([0.4, 1.1, 2.7])
z0 = np.array([14.0, 14.0, 14.0])
d = np.max(np.abs(J_series(sg, z0) - J_asym(sg, z0)) / np.abs(J_asym(sg, z0)))
check("series and asymptotic expansion of J agree at z = 14", d < 1e-8, "relative difference %.1e" % d)

s, mu = 3.0, 1.7
worst = worst_tan = 0.0
for om in (0.5, 1.3, 2.9):
    for th in (0.3, 1.1, 2.4):
        sig = 2 * om / s
        z = np.linspace(4000.0, 4007.0, 200)
        u = np.real(np.exp(1j * th) * J(np.full_like(z, sig), z)) * np.sqrt(z)
        de = np.arctan2(np.sin(th) * np.sinh(np.pi * om / s), np.cos(th) * np.cosh(np.pi * om / s))
        wr = np.arctan2(np.sin(th), np.cos(th) * np.tanh(np.pi * om / s))
        for dd, which in ((de, 0), (wr, 1)):
            f = np.cos(z - np.pi / 4 + dd)
            r = np.max(np.abs(u / np.max(np.abs(u)) - f * np.sign(np.dot(u, f)) / np.max(np.abs(f))))
            if which == 0:
                worst = max(worst, r)
            else:
                worst_tan = max(worst_tan, r)
check("phase at large volume: tan(delta) = tan(theta) tanh(pi om/s)", worst < 2e-3, "error %.1e" % worst)
control("tan(delta) = tan(theta)/tanh(pi om/s)", worst_tan < 2e-3, "error %.2f" % worst_tan)

worst = wrong = 0.0
for om in (0.5, 1.3, 2.9):
    for th in (0.3, 1.1, 2.4):
        sig = 2 * om / s
        a = np.linspace(-14.0, -10.0, 200)
        u = np.real(np.exp(1j * th) * J(np.full_like(a, sig), 2 / s * np.sqrt(mu) * np.exp(s * a / 2)))
        ga = om / s * np.log(mu) - sig * np.log(s) - np.angle(gamma1(1j * sig)) + th
        amp = 1 / np.abs(gamma1(1j * sig))
        worst = max(worst, np.max(np.abs(u / amp - np.cos(om * a + ga))))
        wrong = max(wrong, np.max(np.abs(u / amp - np.cos(om * a + ga - 2 * om / s * np.log(mu)))))
check("phase at small volume: gamma = (om/s) log(mu) - sigma log(s) - arg Gamma(1+i sigma) + theta", worst < 1e-6, "error %.1e" % worst)
control("the same formula with -(om/s) log(mu)", wrong < 1e-6, "error %.2f" % wrong)


# ---------- 2. clock phi: every wall sends the packet back to V = 0 ----------
def theta_from_delta(de, om, s):
    b = np.pi * om / s
    return np.arctan2(np.sin(de) * np.cosh(b), np.cos(de) * np.sinh(b))


class PhiClock:
    """One mode k. States: packets in h. Wall at V = infinity: phase delta, the same for all h (self-adjoint) or a function of h."""

    def __init__(self, s, k, delta, h0=2.0, width=0.2, n=241):
        self.s, self.k = s, k
        self.h = np.linspace(h0 - 6 * width, h0 + 6 * width, n)
        self.dh = self.h[1] - self.h[0]
        c = np.exp(-(self.h - h0) ** 2 / (4 * width ** 2))
        self.c = c / np.sqrt(np.sum(c ** 2) * self.dh)
        self.om = np.sqrt(k ** 2 + self.h ** 2)
        self.sig = 2 * self.om / s
        de = delta(self.h) if callable(delta) else np.full(n, float(delta))
        self.th = theta_from_delta(de, self.om, s)
        # u ~ sqrt(2/pi) cos(om a + gamma) for a -> -infinity, times (d om/dh)^{1/2}
        self.nrm = np.sqrt(2 / np.pi * self.h / self.om) * np.abs(gamma1(1j * self.sig)) * np.exp(1j * self.th)

    def table(self, z):
        S, Z = np.broadcast_arrays(self.sig[:, None], np.asarray(z)[None, :])
        return np.real(self.nrm[:, None] * J(S, Z))

    def z(self, a):
        return 2 / self.s * np.exp(self.s * a / 2)

    def psi(self, tab, phi):
        return (self.c * np.exp(-1j * phi * self.h) * self.dh) @ tab


EPS = 1e-3
a_eps = np.log(EPS) / 3
left = np.arange(-75.0, a_eps + 1e-9, 0.025)
left = np.append(left, a_eps)
mid = np.linspace(a_eps, np.log(1.5 / 2) * 2 / 3, 400)  # up to z = 1/2 for s = 3
zz = np.arange(0.5, 60.0 + 1e-9, 0.01)
phis = (-20.0, -10.0, 0.0, 10.0, 20.0)
for de in (0.0, 1.0, 2.2):
    pc = PhiClock(3.0, 1.0, de)
    tl, tm, tz = pc.table(pc.z(left)), pc.table(pc.z(mid)), pc.table(zz)
    P, N = [], []
    for ph in phis:
        p = trap(np.abs(pc.psi(tl, ph)) ** 2, left)
        f = np.abs(pc.psi(tz, ph)) ** 2
        tail = zz[-1] * np.mean(f[-628:] * zz[-628:]) / zz[-1] ** 2
        P.append(p)
        N.append(p + trap(np.abs(pc.psi(tm, ph)) ** 2, mid) + 2 / 3 * (trap(f / zz, zz) + tail))
    check("clock phi, wall delta = %.1f: the norm is 1 at all phi" % de, max(abs(x - 1) for x in N) < 2e-3,
          "largest error %.1e" % max(abs(x - 1) for x in N))
    check("clock phi, wall delta = %.1f: P(V <= 0.001) -> 1 at both ends" % de, min(P[0], P[4]) > 0.9999 and min(P[1], P[3]) > 0.99 and P[2] < 0.5,
          "phi = -20,-10,0,10,20: " + ", ".join("%.4f" % x for x in P))
    q = []
    for ph in (10.0, 20.0, 40.0):
        m = left <= -0.95 * ph
        q.append(trap(np.abs(pc.psi(tl, ph)[m]) ** 2, left[m]))
    check("clock phi, wall delta = %.1f: P(a <= -0.95 phi) grows towards 1" % de, q[0] < q[1] < q[2] and q[2] > 0.95,
          "phi = 10,20,40: " + ", ".join("%.4f" % x for x in q))
pc = PhiClock(3.0, 1.0, lambda h: 1.5 * (h - 2.0) * 2)
tl, tm, tz = pc.table(pc.z(left)), pc.table(pc.z(mid)), pc.table(zz)
N = []
for ph in (-20.0, -3.0, 0.0, 3.0):
    f = np.abs(pc.psi(tz, ph)) ** 2
    tail = np.mean(f[-628:] * zz[-628:]) / zz[-1]
    N.append(trap(np.abs(pc.psi(tl, ph)) ** 2, left) + trap(np.abs(pc.psi(tm, ph)) ** 2, mid) + 2 / 3 * (trap(f / zz, zz) + tail))
control("a wall whose phase depends on the energy conserves the norm", max(N) - min(N) < 2e-3, "norm between %.4f and %.4f" % (min(N), max(N)))
# without cosmological constant and fluid nothing is reflected: a packet with p > 0 is large in the future
h = pc.h
free = lambda ph, a: (pc.c * np.exp(-1j * ph * h) * np.sqrt(h / pc.om / (2 * np.pi)) * pc.dh) @ np.exp(1j * pc.om[:, None] * a[None, :])
p = trap(np.abs(free(20.0, left)) ** 2, left)
control("P(V <= 0.001) -> 1 for an expanding packet without cosmological constant and without fluid", p > 0.999, "P = %.4f at phi = 20" % p)

# a wall that mixes two shapes
rng = np.random.default_rng(7)


def two_channels(W, ph, a):
    s, k = 3.0, np.array([0.5, 1.5])
    h, dh, c = pc.h, pc.dh, pc.c
    om = np.sqrt(k[:, None] ** 2 + h[None, :] ** 2)
    sig = 2 * om / s
    ep, em = np.exp(np.pi * sig / 2), np.exp(-np.pi * sig / 2)
    psi = np.zeros((2, len(a)), complex)
    z = 2 / s * np.exp(s * a / 2)
    Jp = [J(*np.broadcast_arrays(sig[j][:, None], z[None, :])) for j in range(2)]
    amp_in = np.sqrt(h / om[0] / (2 * np.pi)) * np.sinh(np.pi * sig[0]) * np.sqrt(2 / np.pi) * np.abs(gamma1(1j * sig[0]))
    for i in range(len(h)):
        B = np.linalg.solve(np.diag(ep[:, i]) @ W - np.diag(em[:, i]), np.array([amp_in[i], 0.0]))
        A = W @ B
        for j in range(2):
            f = np.sqrt(np.pi / 2) / np.sinh(np.pi * sig[j, i])
            u = f * ((A[j] * ep[j, i] - B[j] * em[j, i]) * Jp[j][i] + (B[j] * ep[j, i] - A[j] * em[j, i]) * np.conj(Jp[j][i]))
            psi[j] += c[i] * dh * np.exp(-1j * ph * h[i]) * u
    return psi


G = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
W = np.linalg.qr(G)[0]
la = np.arange(-60.0, a_eps, 0.05)
pin, pout = (trap(np.abs(two_channels(W, ph, la)) ** 2, la) for ph in (-20.0, 20.0))
check("clock phi, a wall that mixes two shapes: P(V <= 0.001) = 1 at both ends up to 0.001", max(abs(pin.sum() - 1), abs(pout.sum() - 1)) < 1e-3,
      "before (%.4f, %.4f), after (%.4f, %.4f)" % (pin[0], pin[1], pout[0], pout[1]))
check("the wall has changed the shape", min(pout) > 0.05)
pout2 = trap(np.abs(two_channels(0.8 * W, 20.0, la)) ** 2, la)
control("the same with a matrix that is not unitary", abs(pout2.sum() - 1) < 1e-3, "total %.4f" % pout2.sum())


# ---------- 3. clock T: small volumes have small probabilities, uniformly in T ----------
def gauss(r, T):
    return np.exp(-r ** 2 / (2 * (1 + 2j * T))) / (1 + 2j * T)


rho = np.linspace(1e-6, 9.0, 1801)
worst = 0.0
for T in (0.0, 0.7, 3.0):
    r = np.linspace(0.01, 6.0, 40)
    ex = trap((rho * np.exp(-rho ** 2 / 2 - 1j * T * rho ** 2))[None, :] * np.real(J(np.zeros((40, 1801)), r[:, None] * rho[None, :])), rho)
    worst = max(worst, np.max(np.abs(ex - gauss(r, T))))
check("clock T, radiation, isotropic without scalar momentum: exact packet", worst < 1e-5, "error %.1e" % worst)
r = np.linspace(0, 0.1, 2001)
T = np.linspace(-5, 5, 21)
p = np.array([trap(2 * np.abs(gauss(r, t)) ** 2 * r, r) for t in T])
check("its probability of V <= eps is 1 - exp(-eps^{2/3}/(1+4T^2))", np.max(np.abs(p - (1 - np.exp(-0.01 / (1 + 4 * T ** 2))))) < 1e-9)


class TClock:
    """One mode, om fixed. States: packets in rho = sqrt(lam). Wall at V = 0: phase gamma0, the same for all lam."""

    def __init__(self, s, om, gamma0, r0=1.5, width=0.15, n=241):
        self.s, self.om, self.sig = s, om, 2 * om / s
        self.rho = np.linspace(r0 - 6 * width, r0 + 6 * width, n)
        self.dr = self.rho[1] - self.rho[0]
        c = np.exp(-(self.rho - r0) ** 2 / (4 * width ** 2))
        self.c = c / np.sqrt(np.sum(c ** 2) * self.dr)
        th = gamma0 - self.sig * np.log(self.rho)
        b = np.pi * om / s
        R = np.sqrt(np.cos(th) ** 2 * np.cosh(b) ** 2 + np.sin(th) ** 2 * np.sinh(b) ** 2)
        self.nrm = np.sqrt(2 * self.rho / s) / R * np.exp(1j * th)

    def table(self, r):
        Z = self.rho[:, None] * np.asarray(r)[None, :]
        return np.real(self.nrm[:, None] * J(np.full(Z.shape, self.sig), Z))

    def psi(self, tab, T):
        return (self.c * np.exp(-1j * T * self.rho ** 2) * self.dr) @ tab


Ts = np.concatenate([np.linspace(-20, 20, 81), [-15.3, 7.7]])
for s in (2.0, 3.0, 6.0):
    for g0 in (0.0, 1.0, 2.2):
        tc = TClock(s, 1.2, g0)
        ends = -1.0 - 0.5 * np.arange(16)  # values of log(V)/3; one period of the oscillation is pi/om = 2.6
        eps = np.exp(3 * ends)
        sup = np.zeros(16)
        grids = [np.linspace(e - 24 / s, e, 700) for e in ends]
        tabs = [tc.table(2 / s * np.exp(s * a / 2)) for a in grids]
        for T in Ts:
            for i in range(16):
                sup[i] = max(sup[i], trap(np.exp(s * grids[i]) * np.abs(tc.psi(tabs[i], T)) ** 2, grids[i]))
        q = sup / eps ** (s / 3)
        early, late = q[:6].max(), q[-6:].max()
        check("clock T, s = %d, wall gamma = %.1f: sup over T of P(V <= eps) is of the order eps^{s/3}" % (s, g0), 0.7 < late / early < 1.4,
              "largest quotient for eps from %.0e to %.0e: %.4f, from %.0e to %.0e: %.4f" % (eps[0], eps[5], early, eps[-6], eps[-1], late))
q2 = sup / eps ** (1.25 * s / 3)
control("the faster rate eps^{1.25 s/3}", q2[-6:].max() / q2[:6].max() < 1.4, "the quotient grows by a factor %.0e" % (q2[-6:].max() / q2[:6].max()))

for g0 in (0.0, 2.2):
    tc = TClock(2.0, 1.2, g0)
    al = np.linspace(-14.0, 0.0, 1400)
    tl = tc.table(np.exp(al))
    rr = np.arange(1.0, 130.0 + 1e-9, 0.04)
    tr = tc.table(rr)
    P1, N = [], []
    for T in (-20.0, -5.0, 0.0, 5.0, 20.0):
        f = trap(np.exp(2 * al) * np.abs(tc.psi(tl, T)) ** 2, al)
        P1.append(f)
        N.append(f + trap(np.abs(tc.psi(tr, T)) ** 2 * rr, rr))
    check("clock T, wall gamma = %.1f: the norm is 1 at all T" % g0, max(abs(x - 1) for x in N) < 5e-3, "largest error %.1e" % max(abs(x - 1) for x in N))
    check("clock T, wall gamma = %.1f: P(V <= 1) -> 0 for T -> +-infinity" % g0, max(P1[0], P1[-1]) < 1e-3 and P1[2] > 0.02,
          "T = -20,-5,0,5,20: " + ", ".join("%.1e" % x for x in P1))

# ---------- 4. the ordering: a state that does not move ----------
s, kap = 3.0, 0.6


def J_real(nu, z):
    t = (z / 2) ** nu / np.real(gamma1(nu))
    tot, q = t.copy(), -z * z / 4
    for m in range(1, 80):
        t = t * q / (m * (m + nu))
        tot += t
    return tot


a = np.linspace(-6.0, 1.0, 4001)
u = J_real(2 * kap / s, 2 / s * np.exp(s * a / 2))
d2 = (u[2:] - 2 * u[1:-1] + u[:-2]) / (a[1] - a[0]) ** 2
res = lambda sign: np.max(np.abs(-d2 - np.exp(s * a[1:-1]) * u[1:-1] + sign * kap ** 2 * u[1:-1]))
check("ordering: -u'' - e^{sa} u = -kappa^2 u for u = J_{2 kappa/s}", res(1) < 1e-3, "residual %.1e" % res(1))
control("the same with +kappa^2", res(-1) < 1e-3, "residual %.2f" % res(-1))


# ---------- 5. the two estimates that do not see the wall ----------
def rk4(f, y, x0, x1, n):
    dx = (x1 - x0) / n
    x = x0
    out = [y]
    for _ in range(n):
        k1 = f(x, y); k2 = f(x + dx / 2, y + dx / 2 * k1); k3 = f(x + dx / 2, y + dx / 2 * k2); k4 = f(x + dx, y + dx * k3)
        y = y + dx / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x += dx
        out.append(y)
    return np.array(out)


# clock phi: the solution that decays to the left has a current of the size of its energy, uniformly in k, mu, lam, e
K, M, L, EE = (g.ravel() for g in np.meshgrid([0.0, 1.0, 6.0, 20.0], [1e-3, 1.0, 1e3, 1e5], [0.5, 2.0], [1e-3, 1.0], indexing="ij"))
s = 3.0
a0, a1, n = -14.0, 0.0, 14000
Q = lambda a: K ** 2 + L + M * np.exp(s * a)
om = np.sqrt(K ** 2 + L + 1j * EE)
A = np.linspace(a0, a1, n + 1)
y0 = np.array([np.ones_like(om), -1j * om])
sol = rk4(lambda a, y: np.array([y[1], -(Q(a) + 1j * EE) * y[0]]), y0, a0, a1, n)
q = np.array([Q(x) for x in A])
E = np.sqrt(q) * np.abs(sol[:, 0]) ** 2 + np.abs(sol[:, 1]) ** 2 / np.sqrt(q)
jj = -np.imag(np.conj(sol[:, 0]) * sol[:, 1])
m1 = np.min(jj / E)
check("clock phi: current >= const * energy to the left, k <= 20, mu <= 1e5", m1 > 0.15, "smallest quotient %.3f" % m1)
re0 = np.real(sol[:, 0]), np.real(sol[:, 1])
control("the same for the real part of the solution", np.min(-np.imag(np.conj(re0[0]) * re0[1])) > 0.15)
# clock T: the same to the right, for the solution that decays at infinite volume
K, L, EE = (g.ravel() for g in np.meshgrid([0.0, 1.0, 6.0, 20.0], [0.5, 2.0], [1e-3, 1.0], indexing="ij"))
Q = lambda a: K ** 2 + L * np.exp(s * a)
qc = lambda a: K ** 2 + (L + 1j * EE) * np.exp(s * a)
a0, a1, n = 4.0, 0.0, 40000
q0 = qc(a0)
y0 = np.array([np.ones_like(q0), 1j * np.sqrt(q0) - s * (L + 1j * EE) * np.exp(s * a0) / (4 * q0)])
sol = rk4(lambda a, y: np.array([y[1], -qc(a) * y[0]]), y0, a0, a1, n)
A = np.linspace(a0, a1, n + 1)
q = np.array([Q(x) for x in A])
E = np.sqrt(q) * np.abs(sol[:, 0]) ** 2 + np.abs(sol[:, 1]) ** 2 / np.sqrt(q)
m2 = np.min(np.imag(np.conj(sol[:, 0]) * sol[:, 1]) / E)
check("clock T: current >= const * energy to the right, k <= 20", m2 > 0.1, "smallest quotient %.3f" % m2)

# ---------- 6. the mean volume with a cosmological constant (s = 6, isotropic) ----------
pc = PhiClock(6.0, 0.0, 1.0)
cuts = [15.0, 30.0, 60.0, 120.0]
zz = np.arange(0.5, 120.0 + 1e-9, 0.02)
f = np.abs(pc.psi(pc.table(zz), 1.0)) ** 2  # V da = dz up to a constant
part = [trap(f[zz <= c + 1e-9], zz[zz <= c + 1e-9]) for c in cuts]
inc = np.diff(part)
check("mean volume with a cosmological constant: equal increments for equal steps of log V (divergence)", inc.max() / inc.min() < 1.05 and inc.min() > 0,
      ", ".join("%.4f" % x for x in inc))

print("RESULT ALL CHECKS PASSED" if not bad else "RESULT %d CHECKS DID NOT PASS" % len(bad))
raise SystemExit(1 if bad else 0)
