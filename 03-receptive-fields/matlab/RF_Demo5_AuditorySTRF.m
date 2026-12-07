%% Optional Demo 5 -- A spectrotemporal receptive-field (STRF) model
% Synthetic illustration. Signed model outputs are NOT measured spike rates.
% Try changing sweepSlope. Base MATLAB only.
clear; close all; clc;
sweepSlope=5; % octaves per second
f=linspace(-2,2,65); t=linspace(-.2,.2,81);
[T,F]=meshgrid(t,f);
taper=exp(-.5*(T/.105).^2);
K=(exp(-.5*((F-sweepSlope*T)/.27).^2) - ...
   .7*exp(-.5*((F-(sweepSlope*T+.7))/.27).^2)).*taper;
K=K/sum(abs(K(:)));
up=makeSweep(F,T,sweepSlope);
down=makeSweep(F,T,-sweepSlope);
tone=makeSweep(F,T,0);
responses=[sum(K(:).*up(:)),sum(K(:).*down(:)),sum(K(:).*tone(:))];
figure('Color','w','Name','RF Demo 5: Auditory STRF');
subplot(2,2,1); imagesc(t,f,K); axis xy; colorbar;
    title('Example auditory STRF'); xlabel('Time (s)'); ylabel('Frequency (octaves)');
subplot(2,2,2); imagesc(t,f,up); axis xy; colormap(gca,gray); colorbar;
    title('Upward frequency sweep'); xlabel('Time (s)'); ylabel('Frequency (octaves)');
subplot(2,2,3); imagesc(t,f,down); axis xy; colormap(gca,gray); colorbar;
    title('Downward frequency sweep'); xlabel('Time (s)'); ylabel('Frequency (octaves)');
subplot(2,2,4); bar(responses); yline(0,'--');
    set(gca,'XTickLabel',{'Up','Down','Tone'});
    ylabel('Signed model response (a.u.)'); title('Linear overlap with STRF');
sgtitle('Optional Demo 5 -- Auditory time-frequency selectivity');
fprintf('Demo 5 (up/down/tone): %.4f %.4f %.4f\n',responses);

function S=makeSweep(F,T,slope)
    S=exp(-.5*((F-slope*T)/.19).^2).*exp(-.5*(T/.145).^2);
end
