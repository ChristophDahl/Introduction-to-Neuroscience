%% Demo 1 -- Map a simulated ON-centre/OFF-surround receptive field
% Original teaching example. Synthetic responses; no toolboxes required.
% Try changing spotRadius, surroundStrength, or nRepeats.
clear; close all; clc;
rng(2026);
N=65; axisV=linspace(-7,7,N); [X,Y]=meshgrid(axisV,axisV);
spotRadius=.75; surroundStrength=1.0; baselineHz=12; gainHz=65;
nRepeats=30; trialDuration=0.25;
Gc=exp(-(X.^2+Y.^2)/(2*1.0^2)); Gc=Gc/sum(Gc(:));
Gs=exp(-(X.^2+Y.^2)/(2*2.8^2)); Gs=Gs/sum(Gs(:));
K=Gc-surroundStrength*Gs;
pos=linspace(-5,5,21); expected=zeros(numel(pos)); measured=expected;
for iy=1:numel(pos)
    for ix=1:numel(pos)
        S=double((X-pos(ix)).^2+(Y-pos(iy)).^2<=spotRadius^2);
        lambda=max(0,baselineHz+gainHz*sum(K(:).*S(:)));
        expected(iy,ix)=lambda;
        nSpikes=0;
        for rep=1:nRepeats
            nSpikes=nSpikes+poissonScalar(lambda*trialDuration);
        end
        measured(iy,ix)=nSpikes/(nRepeats*trialDuration);
    end
end
S0=double(X.^2+Y.^2<=spotRadius^2);
Ssur=double((X-3).^2+Y.^2<=spotRadius^2);
centreHz=max(0,baselineHz+gainHz*sum(K(:).*S0(:)));
surroundHz=max(0,baselineHz+gainHz*sum(K(:).*Ssur(:)));
fullHz=max(0,baselineHz+gainHz*sum(K(:)));
fprintf('Demo 1: baseline %.1f Hz; centre %.1f; surround %.1f; full-field %.1f\n', ...
        baselineHz,centreHz,surroundHz,fullHz);
figure('Color','w','Name','RF Demo 1: Centre-surround');
subplot(2,2,1); imagesc(axisV,axisV,K); axis image xy; colorbar;
    title('Model receptive field'); xlabel('Visual position'); ylabel('Visual position');
subplot(2,2,2); imagesc(pos,pos,measured-baselineHz); axis image xy; colorbar;
    title('Measured response to light flashes'); xlabel('Flash x-position'); ylabel('Flash y-position');
subplot(2,2,3); mid=ceil(numel(pos)/2);
    plot(pos,expected(mid,:),'LineWidth',2); hold on;
    plot(pos,measured(mid,:),'o','MarkerSize',4);
    yline(baselineHz,'--'); grid on;
    xlabel('Flash x-position (y=0)'); ylabel('Firing rate (Hz)');
    legend('Expected','Measured','Baseline','Location','best');
    title('Scan through receptive field');
subplot(2,2,4); bar([centreHz,surroundHz,fullHz]); hold on;
    yline(baselineHz,'--'); grid on;
    set(gca,'XTickLabel',{'Centre','Surround','Full field'});
    ylabel('Firing rate (Hz)'); title('More light is not always more spikes');
sgtitle('Demo 1 -- ON-centre/OFF-surround (synthetic data)');

function n = poissonScalar(mu)
% Knuth sampler avoids Statistics and Machine Learning Toolbox.
    if mu<=0, n=0; return; end
    cutoff=exp(-mu); product=1; count=0;
    while product>cutoff
        count=count+1;
        product=product*rand;
    end
    n=count-1;
end
