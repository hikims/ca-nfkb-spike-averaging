"""Symbolic derivation of Theorem 3: expansion of Lemma 1 in 1/tau (sympy). Prints the zeroth order (must be 1) and the
first-order coefficient of <x0>/x0_bar; the coefficient depends on the interval distribution only through c_v^2."""
import sympy as sp

e, up, sD, w, m, c2, M3 = sp.symbols("epsilon u_p s_D w mu c2 M3", positive=True)  # e = 1/tau
k = (up + sD) * e
g = sD * e
xs = up / (up + sD)
b = sp.exp(-k * w)
L = 1 - g * m + g**2 * m**2 * (1 + c2) / 2 - g**3 * M3 / 6       # Laplace transform, M3 = E[T^3]
a = xs * (1 - b)
EY = a / (1 - b * L)
EZ = EY * L
xbar = (EY * (1 - L) / g + xs * w + (EZ - xs) * (1 - b) / k) / (w + m)
ub = up * w / (w + m)
x0 = ub / (ub + sD)
ser = sp.series(sp.simplify(xbar / x0), e, 0, 2).removeO()
print("zeroth order:", sp.simplify(ser.coeff(e, 0)))
c1 = sp.factor(ser.coeff(e, 1))
print("first-order coefficient (x 1/tau):", c1)
target = -c2 * m**2 / (2 * (m + w)) * sD * ub / (sD + ub)
print("equals -c2 mu^2/(2(mu+w)) s0 ub/(s0+ub):", sp.simplify(c1 - target) == 0)
