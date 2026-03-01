import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from io import StringIO

data_str = """
0.0000 13556
0.0097 10336
0.0195  8466
0.0293  6906
0.0390  6176
0.0487  5256
0.0586  4865
0.0689  4264
0.0791  3872
0.0896  3562
0.1002  3257
0.1112  3071
0.1225  2812
0.1410  2321
0.2810  1037
0.4150   496
0.5520   240
0.6931   159
0.8301   117
0.9616   119
1.0954   101
"""

data = np.loadtxt(StringIO(data_str))
d = data[:, 0]
N = data[:, 1]

def model(d, n1, n2, mi1, mi2, nB):
    return n1 * np.exp(-mi1 * d) + n2 * np.exp(-mi2 * d) + nB

initial_guesses = [10000, 3000, 15, 2, 100]

par, cov = curve_fit(model, d, N, sigma=np.sqrt(N), p0=initial_guesses, absolute_sigma=True)

print("Optimized Parameters:", par)

plt.scatter(d, N, label='Data')
plt.plot(d, model(d, *par), color='red', label='Fit')
plt.yscale('log')
plt.legend()
plt.show()

with open('fit_parameters.txt', 'w') as f:
    f.write("Optimized Parameters:\n")
    f.write(f"n1: {par[0]}\n")
    f.write(f"n2: {par[1]}\n")
    f.write(f"mi1: {par[2]}\n")
    f.write(f"mi2: {par[3]}\n")
    f.write(f"nB: {par[4]}\n")