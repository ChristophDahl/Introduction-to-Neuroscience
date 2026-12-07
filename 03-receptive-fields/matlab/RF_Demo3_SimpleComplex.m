%% Demo 3 -- Simple versus complex cell: quadrature energy model
% Synthetic. Phase-tolerant within RF; NOT position-invariant everywhere.
% Signed simple-cell output is a filter output, not firing rate.
clear; close all; clc;
preferredDeg=30; freq=.62;
N=131; a=linspace(-3.5,3.5,N); [X,Y]=meshgrid(a,a);
t=preferredDeg*pi/180;
u=X*cos(t)+Y*sin(t); v=-X*sin(t)+Y*cos(t);
env=exp(-.5*((u/1.7).^2+(v/1.0).^2));
Kc=env.*cos(2*pi*freq*v); Ks=env.*sin(2*pi*freq*v);
Kc=Kc-mean(Kc(:)); Ks=Ks-mean(Ks(:));
normVal=sqrt(sum(Kc(:).^2)+sum(Ks(:).^2));
Kc=Kc/normVal; Ks=Ks/normVal;
phases=linspace(0,2*pi,121); response=zeros(numel(phases),2);
for j=1:numel(phases)
    S=makeStimulus(u,v,freq,phases(j),0);
    response(j,:)=getResponses(Kc,Ks,S);
end
shifts=linspace(-4,4,121); shiftResponse=zeros(size(shifts));
for j=1:numel(shifts)
    S=makeStimulus(u,v,freq,0,shifts(j));
    r=getResponses(Kc,Ks,S); shiftResponse(j)=r(2);
end
figure('Color','w','Name','RF Demo 3: Simple vs complex');
subplot(2,2,1); imagesc(a,a,Kc); axis image xy; colorbar;
    xlabel('Visual x'); ylabel('Visual y'); title('Even-phase filter');
subplot(2,2,2); imagesc(a,a,Ks); axis image xy; colorbar;
    xlabel('Visual x'); ylabel('Visual y'); title('Odd-phase filter');
subplot(2,2,3); plot(phases*180/pi,response(:,1),'LineWidth',2); hold on;
    plot(phases*180/pi,response(:,2),'LineWidth',2); grid on;
    xlabel('Grating phase (deg)'); ylabel('Response (a.u.)');
    legend('Simple: signed output','Complex: energy output','Location','best');
    title('Phase sensitivity versus tolerance');
subplot(2,2,4); plot(shifts,shiftResponse,'LineWidth',2); grid on;
    xlabel('Stimulus-envelope displacement'); ylabel('Energy output (a.u.)');
    title('Tolerance is confined to the RF region');
sgtitle('Demo 3 -- Quadrature model of complex-cell responses');
fprintf('Demo 3: complex energy = sqrt(even^2 + odd^2); not full position invariance.\n');

function S=makeStimulus(u,v,freq,phase,displacement)
    aperture=exp(-.5*((u/2.4).^2+((v-displacement)/2.4).^2));
    S=aperture.*cos(2*pi*freq*v+phase);
end
function r=getResponses(Kc,Ks,S)
    e=sum(Kc(:).*S(:)); o=sum(Ks(:).*S(:));
    r=[e,hypot(e,o)];
end
