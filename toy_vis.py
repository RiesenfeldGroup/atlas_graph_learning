import numpy as np
import matplotlib.pyplot as plot

from manifold_utils import *


np.random.seed(42)
H = np.diag([3, -3])

#theta = 2*np.pi * np.random.rand()
#cost = np.cos(theta)
#sint = np.sin(theta)

r2o2 = np.sqrt(2) / 2

# Orthogonal matrix
Q = np.array([[r2o2, -r2o2, 0],
                [r2o2, r2o2, 0],
                [0, 0, 1]])
L = Q[:, :2]
M = Q[:, 2].reshape(-1, 1)

x_0 = np.ones(3)

rad = 3.0

plot_quad_shell_3D(x_0, L, M, H, rad)

fig = plt.gcf()
fig.savefig("goober.png")
