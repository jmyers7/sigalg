"""Plot a Black-Scholes pricing surface."""

import matplotlib.pyplot as plt
import numpy as np
import sigalg as sa

sa.style.set_style()

dt = 0.01
T = sa.Time.continuous(start=0, stop=1, dt=dt)
K, r, sigma = 50, 0.05, 0.1

s = np.linspace(0.1, 100, num=500)
t_grid, s_grid = np.meshgrid(T, s)

f = sa.BlackScholes.formula(t=t_grid, S=s_grid, K=K, r=0.05, sigma=0.1)

fig, ax = plt.subplots(subplot_kw={"projection": "3d"}, figsize=(6, 5))
ax.plot_surface(t_grid, s_grid, f)
ax.set_xlabel("t")
ax.set_ylabel("s")
ax.view_init(elev=25, azim=-160)
fig.suptitle(
    "Black-Scholes price function $f(s,t)$\nfor a European call with strike $K=50$"
)
plt.tight_layout()
plt.show()
