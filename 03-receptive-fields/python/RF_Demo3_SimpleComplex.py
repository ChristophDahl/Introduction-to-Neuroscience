"""Demo 3: phase-sensitive simple model vs phase-tolerant energy model.

Quadrature Gabor pair. Increased phase tolerance is local: it is not
complete position, scale, or identity invariance. No toolbox beyond NumPy/Matplotlib.
"""
import numpy as np
import matplotlib.pyplot as plt

PREFERRED_DEG = 30
SPATIAL_FREQ = 0.62
N = 131
coord = np.linspace(-3.5,3.5,N)
X,Y=np.meshgrid(coord,coord)
angle=np.deg2rad(PREFERRED_DEG)
u=X*np.cos(angle)+Y*np.sin(angle)
v=-X*np.sin(angle)+Y*np.cos(angle)
env=np.exp(-.5*((u/1.7)**2+(v/1.0)**2))
Kc=env*np.cos(2*np.pi*SPATIAL_FREQ*v)
Ks=env*np.sin(2*np.pi*SPATIAL_FREQ*v)
Kc=Kc-Kc.mean()
Ks=Ks-Ks.mean()
norm = np.sqrt(np.sum(Kc**2)+np.sum(Ks**2))
Kc,Ks=Kc/norm,Ks/norm

def stimulus(phase, displacement=0):
    # Gaussian-windowed grating: phase = local translation of dark/light bars.
    aperture=np.exp(-.5*(((u)/2.4)**2+((v-displacement)/2.4)**2))
    return aperture*np.cos(2*np.pi*SPATIAL_FREQ*v+phase)

def responses(stim):
    a=float(np.sum(Kc*stim))
    b=float(np.sum(Ks*stim))
    return a, np.hypot(a,b)

phases=np.linspace(0,2*np.pi,121)
phase_rates=np.array([responses(stimulus(p)) for p in phases])
shifts=np.linspace(-4,4,121)
shift_rates=np.array([responses(stimulus(0,d)) for d in shifts])
fig,axs=plt.subplots(2,2,figsize=(11.5,8),constrained_layout=True)
for a,k,title in zip(axs[0],[Kc,Ks],['Even-phase filter','Odd-phase filter']):
    vmax=max(abs(Kc).max(),abs(Ks).max())
    a.imshow(k,origin='lower',extent=[-3.5,3.5,-3.5,3.5],cmap='RdBu_r',vmin=-vmax,vmax=vmax)
    a.set(xlabel='Visual x',ylabel='Visual y',title=title)
axs[1,0].plot(np.rad2deg(phases),phase_rates[:,0],label='Simple: signed linear output',lw=2)
axs[1,0].plot(np.rad2deg(phases),phase_rates[:,1],label='Complex: energy output',lw=2)
axs[1,0].set(xlabel='Grating phase (deg)',ylabel='Response (a.u.)',title='Moving dark/light phase within one RF')
axs[1,0].legend(fontsize=8)
axs[1,1].plot(shifts,shift_rates[:,1],lw=2,label='Energy-model output')
axs[1,1].set(xlabel='Stimulus-envelope displacement',ylabel='Response (a.u.)',title='Tolerance is limited to the receptive-field region')
axs[1,1].legend(fontsize=8)
fig.suptitle('Demo 3 — Simple versus complex cell: quadrature energy model',fontsize=13)
print('Demo 3: signed simple-cell filter output can be negative (it is not a firing rate).')
print('Complex = sqrt(even_response^2 + odd_response^2); phase tolerance is local.')
plt.show()
