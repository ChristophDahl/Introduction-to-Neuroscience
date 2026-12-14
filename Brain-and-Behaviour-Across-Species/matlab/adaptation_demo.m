% Evolutionary adaptation: a minimal individual-based model.
% Compatible with MATLAB R2020a; no additional toolbox required.
clear; close all; clc;
rng(19);
N = 600;
GENERATIONS = 90;
CHANGE_AT = 40; % generation 0 to 39: first environment
OPTIMUM_1 = 0.30;
OPTIMUM_2 = 0.75;
SELECTION_WIDTH = 0.16; % smaller = stronger selection
HERITABILITY_NOISE = 0.035;

traits = max(0,min(1, OPTIMUM_1 + 0.11*randn(N,1)));
means = zeros(GENERATIONS,1);
snapshots = cell(3,1);
selectedGens = [0, CHANGE_AT-1, GENERATIONS-1];
for g = 0:GENERATIONS-1
    ix = find(selectedGens==g);
    if ~isempty(ix), snapshots{ix} = traits; end
    means(g+1) = mean(traits);
    if g < CHANGE_AT, optimum = OPTIMUM_1;
    else, optimum = OPTIMUM_2; end
    fitness = exp(-0.5*((traits-optimum)/SELECTION_WIDTH).^2);
    probabilities = fitness/sum(fitness);
    % Inverse-CDF sampling of parents, without Statistics Toolbox.
    cdf = [0; cumsum(probabilities)]; cdf(end) = 1;
    [~, parentIdx] = histc(rand(N,1),cdf);
    parentIdx = max(1,min(N,parentIdx));
    traits = max(0,min(1,traits(parentIdx) + HERITABILITY_NOISE*randn(N,1)));
end

figure('Color','w','Position',[100 100 1100 440]);
subplot(1,2,1); hold on;
edges = linspace(0,1,31);
styles = {'-','--','-'};
for k = 1:3
    counts = histcounts(snapshots{k},edges,'Normalization','pdf');
    mids = (edges(1:end-1)+edges(2:end))/2;
    plot(mids,counts,'LineStyle',styles{k},'LineWidth',2);
end
xlabel('Inherited trait value'); ylabel('Probability density');
title('Population trait distributions'); xlim([0 1]);
legend('Generation 0','Generation 39','Generation 89','Location','northwest');
box off;
subplot(1,2,2); hold on;
plot(0:GENERATIONS-1,means,'k-','LineWidth',2);
plot([0 CHANGE_AT-1],[OPTIMUM_1 OPTIMUM_1],'--','Color',[.4 .4 .4]);
plot([CHANGE_AT GENERATIONS-1],[OPTIMUM_2 OPTIMUM_2],'--','Color',[.4 .4 .4]);
plot([CHANGE_AT CHANGE_AT],[0 1],':','Color',[.65 .65 .65]);
xlabel('Generation'); ylabel('Mean inherited trait');
title('Adaptation after environmental change');
xlim([0 GENERATIONS-1]); ylim([0 1]);
legend('Population mean','Ecological optimum','Location','southeast');
box off;
set(findall(gcf,'Type','axes'),'FontName','Arial','FontSize',11,'TickDir','out');
[folder,~,~] = fileparts(mfilename('fullpath'));
print(gcf,fullfile(folder,'..','figures','adaptation_demo_matlab.png'),'-dpng','-r180');
fprintf('Initial mean %.3f; at change %.3f; final mean %.3f\n',means(1),means(CHANGE_AT+1),means(end));
