"""Optional Demo 5: a spectrotemporal receptive-field (STRF) toy model.

Shows frequency-by-time sensitivity and how sweep direction affects overlap.
The linear output is NOT a measured firing rate. NumPy/Matplotlib only.
"""
import numpy as np
import matplotlib.pyplot as plt

SWEEP_SLOPE_OCT_PER_S = 5.0
frequency_octaves = np.linspace(-2,2,65)  # octaves relative to a reference tone
lags_s = np.linspace(-0.2,0.2,81)
F,T=np.meshgrid(frequency_octaves,lags_s,indexing='ij')

def band(center,width):
    return np.exp(-0.5*((F-center)/width)**2)

def taper():
    return np.exp(-0.5*(T/.105)**2)

K=(band(SWEEP_SLOPE_OCT_PER_S*T,.27)
   -0.70*band(SWEEP_SLOPE_OCT_PER_S*T+.70,.27))*taper()
K=K/np.sum(abs(K))

def sweep(slope):
    return band(slope*T,.19)*np.exp(-.5*(T/.145)**2)

up=sweep(SWEEP_SLOPE_OCT_PER_S)
down=sweep(-SWEEP_SLOPE_OCT_PER_S)
stationary=sweep(0)
stimuli=[up,down,stationary]
results=[np.sum(K*S) for S in stimuli]

fig,axs=plt.subplots(2,2,figsize=(11.5,8),constrained_layout=True)
lim=max(abs(K.min()),abs(K.max()))
axs[0,0].imshow(K,origin='lower',aspect='auto',extent=[lags_s[0],lags_s[-1],-2,2],
                cmap='RdBu_r',vmin=-lim,vmax=lim)
axs[0,0].set(title='Example auditory spectrotemporal RF',xlabel='Time relative to reference (s)',
             ylabel='Frequency (octaves)')
axs[0,1].imshow(up,origin='lower',aspect='auto',extent=[lags_s[0],lags_s[-1],-2,2],cmap='gray_r')
axs[0,1].set(title='Upward frequency sweep',xlabel='Time (s)',ylabel='Frequency (octaves)')
axs[1,0].imshow(down,origin='lower',aspect='auto',extent=[lags_s[0],lags_s[-1],-2,2],cmap='gray_r')
axs[1,0].set(title='Downward frequency sweep',xlabel='Time (s)',ylabel='Frequency (octaves)')
axs[1,1].bar(['Up sweep','Down sweep','Pure tone'],results,color=['#1b7a84','#b26b4d','#838da2'])
axs[1,1].axhline(0,ls='--',c='gray')
axs[1,1].set(title='Linear overlap with STRF',ylabel='Signed model response (a.u.)')
fig.suptitle('Optional Demo 5 — Spectrotemporal receptive fields (synthetic)',fontsize=13)
print('Optional auditory STRF: up, down, tone signed outputs',np.round(results,4))
plt.show()
