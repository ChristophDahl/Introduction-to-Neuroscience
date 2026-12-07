"""Demo 2: a Gabor-like linear simple-cell model and orientation tuning.

Synthetic responses, not recorded V1 neurons. Requires NumPy and Matplotlib.
Vary PREFERRED_DEG, BAR_WIDTH, or BAR_DISPLACEMENT.
"""
import numpy as np
import matplotlib.pyplot as plt

PREFERRED_DEG = 35.0
BAR_WIDTH = 0.19
BAR_DISPLACEMENT = 0.0
N = 121
coord = np.linspace(-3.5, 3.5, N)
X, Y = np.meshgrid(coord, coord)

def axes(degrees):
    theta = np.deg2rad(degrees)
    along = X*np.cos(theta) + Y*np.sin(theta)
    across = -X*np.sin(theta) + Y*np.cos(theta)
    return along, across

along, across = axes(PREFERRED_DEG)
K = np.exp(-0.5*((along/1.8)**2 + (across/0.85)**2))*np.cos(2*np.pi*0.58*across)
# Centre weights to avoid simple uniform-luminance sensitivity.
K = K - K.mean()
K /= np.sum(abs(K))

def bright_bar(angle_deg, shift=0):
    u, v = axes(angle_deg)
    return np.exp(-0.5*((u/2.4)**2 + ((v-shift)/BAR_WIDTH)**2))

def linear_response(stimulus):
    return np.sum(K*stimulus)

angles = np.arange(0,180,5)
r = np.array([max(0,linear_response(bright_bar(a))) for a in angles])
shifts = np.linspace(-1.5,1.5,101)
shift_response = np.array([linear_response(bright_bar(PREFERRED_DEG, d)) for d in shifts])

fig, ax = plt.subplots(2,2,figsize=(11.5,8),constrained_layout=True)
lim = max(abs(K.min()), abs(K.max()))
im=ax[0,0].imshow(K, origin='lower', extent=[-3.5,3.5,-3.5,3.5], cmap='RdBu_r',vmin=-lim,vmax=lim)
ax[0,0].set(title=f'Simple-cell receptive field (preferred {PREFERRED_DEG:.0f}°)',xlabel='Visual x',ylabel='Visual y')
fig.colorbar(im,ax=ax[0,0],label='ON (+) / OFF (−) weights')
ax[0,1].imshow(bright_bar(PREFERRED_DEG, BAR_DISPLACEMENT),origin='lower',extent=[-3.5,3.5,-3.5,3.5],cmap='gray',vmin=0,vmax=1)
ax[0,1].set(title='Test stimulus: oriented bright bar',xlabel='Visual x',ylabel='Visual y')
ax[1,0].plot(angles, r, lw=2)
ax[1,0].axvline(PREFERRED_DEG,ls='--',color='gray')
ax[1,0].set(title='Orientation tuning (rectified linear output)',xlabel='Bar orientation (deg)',ylabel='Model response (a.u.)',xlim=(0,180))
ax[1,1].plot(shifts,shift_response,lw=2)
ax[1,1].axhline(0,color='gray',lw=.8)
ax[1,1].set(title='Sensitivity to exact bar position',xlabel='Bar displacement (visual units)',ylabel='Signed filter output (a.u.)')
fig.suptitle('Demo 2 — V1-like simple-cell orientation and position tuning',fontsize=13)
print('Demo 2: response uses a Gabor-like model; no simulated spikes or experimental data.')
plt.show()
