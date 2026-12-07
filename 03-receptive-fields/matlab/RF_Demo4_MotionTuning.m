%% Demo 4 -- Moving dots and illustrative MT-like tuning
% The response model is phenomenological. It takes motion parameters rather
% than extracting motion from the displayed dot images. No toolboxes needed.
clear; close all; clc; rng(2026);
preferredDirection=90; preferredSpeed=8; coherence=.70;
testDirection=90; testSpeed=8; dt=.12; nDots=110;
pos=-5+10*rand(nDots,2);
directions=360*rand(nDots,1);
coherent=rand(nDots,1)<coherence;
directions(coherent)=testDirection;
velocity=[cosd(directions),sind(directions)];
pos2=mod(pos+testSpeed*dt*velocity+5,10)-5;
angles=0:5:360; speeds=linspace(1,25,100);
figure('Color','w','Name','RF Demo 4: Motion tuning');
subplot(2,2,1); scatter(pos(~coherent,1),pos(~coherent,2),15,[.6 .6 .6],'filled'); hold on;
    scatter(pos(coherent,1),pos(coherent,2),15,[.1 .6 .65],'filled');
    axis([-5 5 -5 5]); axis square; xlabel('Visual x'); ylabel('Visual y');
    title('Random dots: frame 1');
subplot(2,2,2); scatter(pos2(~coherent,1),pos2(~coherent,2),15,[.6 .6 .6],'filled'); hold on;
    scatter(pos2(coherent,1),pos2(coherent,2),15,[.1 .6 .65],'filled');
    axis([-5 5 -5 5]); axis square; xlabel('Visual x'); ylabel('Visual y');
    title('Random dots: frame 2 (120 ms later)');
subplot(2,2,3);
    plot(angles,rate(angles,preferredSpeed,.2,preferredDirection,preferredSpeed),'LineWidth',2); hold on;
    plot(angles,rate(angles,preferredSpeed,.7,preferredDirection,preferredSpeed),'LineWidth',2);
    plot(angles,rate(angles,preferredSpeed,1,preferredDirection,preferredSpeed),'LineWidth',2);
    grid on; xlabel('Motion direction (deg)'); ylabel('Rate (Hz)');
    legend('20% coherence','70% coherence','100% coherence','Location','best');
    title('Illustrative direction tuning');
subplot(2,2,4); plot(speeds,rate(preferredDirection,speeds,.7,preferredDirection,preferredSpeed),'LineWidth',2);
    xline(preferredSpeed,'--'); grid on;
    xlabel('Motion speed (deg/s)'); ylabel('Rate (Hz)');
    title('Illustrative speed tuning');
sgtitle('Demo 4 -- MT-like tuning and random-dot display');
fprintf('Demo 4: dot frames are not computational inputs to the rate model.\n');

function r=rate(direction,speed,coherence,preferredDirection,preferredSpeed)
    dg=exp(2.8*(cosd(direction-preferredDirection)-1));
    sg=exp(-.5*(log(speed/preferredSpeed)/.65).^2);
    r=5+50*coherence.*dg.*sg;
end
