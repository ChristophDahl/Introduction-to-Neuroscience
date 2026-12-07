%% Demo 2 -- Orientation tuning of a Gabor-like simple-cell model
% Original teaching example. Synthetic, not neural recordings.
% Try changing preferredDeg, barWidth or barDisplacement.
clear; close all; clc;
preferredDeg=35; barWidth=.19; barDisplacement=0;
N=121; a=linspace(-3.5,3.5,N); [X,Y]=meshgrid(a,a);
[along,across]=localAxes(X,Y,preferredDeg);
K=exp(-.5*((along/1.8).^2+(across/.85).^2)).*cos(2*pi*.58*across);
K=K-mean(K(:)); K=K/sum(abs(K(:)));
theta=0:5:175; rates=zeros(size(theta));
for j=1:numel(theta)
    S=localBar(X,Y,theta(j),barWidth,0);
    rates(j)=max(0,sum(K(:).*S(:)));
end
shift=linspace(-1.5,1.5,101); shiftRates=zeros(size(shift));
for j=1:numel(shift)
    S=localBar(X,Y,preferredDeg,barWidth,shift(j));
    shiftRates(j)=sum(K(:).*S(:));
end
S=localBar(X,Y,preferredDeg,barWidth,barDisplacement);
figure('Color','w','Name','RF Demo 2: Orientation tuning');
subplot(2,2,1); imagesc(a,a,K); axis image xy; colorbar;
    title(sprintf('Simple-cell RF (preferred %g deg)',preferredDeg));
    xlabel('Visual x'); ylabel('Visual y');
subplot(2,2,2); imagesc(a,a,S); axis image xy; colormap(gca,gray); colorbar;
    title('Test stimulus: bright bar'); xlabel('Visual x'); ylabel('Visual y');
subplot(2,2,3); plot(theta,rates,'LineWidth',2); xline(preferredDeg,'--'); grid on;
    xlabel('Bar orientation (deg)'); ylabel('Rectified output (a.u.)');
    title('Orientation tuning'); xlim([0,180]);
subplot(2,2,4); plot(shift,shiftRates,'LineWidth',2); yline(0,'--'); grid on;
    xlabel('Bar displacement'); ylabel('Signed filter output (a.u.)');
    title('Position dependence');
sgtitle('Demo 2 -- V1-like orientation tuning (synthetic model)');

function [u,v]=localAxes(X,Y,degrees)
    t=degrees*pi/180;
    u=X*cos(t)+Y*sin(t);
    v=-X*sin(t)+Y*cos(t);
end
function S=localBar(X,Y,degrees,width,displacement)
    [u,v]=localAxes(X,Y,degrees);
    S=exp(-.5*((u/2.4).^2+((v-displacement)/width).^2));
end
