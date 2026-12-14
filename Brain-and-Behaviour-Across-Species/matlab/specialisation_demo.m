% DEMO 2 | Ecological tradeoffs and habitat-specific adaptation.
% MATLAB R2020a compatible; deterministic phenotype-frequency model.
clear; close all; clc;
traits = linspace(0,1,201)'; generations = 200;
mutation = .012; width = .21;
fitA = exp(-.5*((traits-.20)/width).^2);
fitB = exp(-.5*((traits-.80)/width).^2);
props = [.90 .50]; trajectories = zeros(generations,2);
for k = 1:2
    fitness = props(k)*fitA+(1-props(k))*fitB;
    density = exp(-.5*((traits-.5)/.13).^2);
    density = density/sum(density);
    for g = 1:generations
        trajectories(g,k) = sum(density.*traits);
        selected = density.*fitness; selected = selected/sum(selected);
        moved = selected;
        moved(2:end-1) = (1-mutation)*selected(2:end-1) + ...
            (mutation/2)*(selected(1:end-2)+selected(3:end));
        moved(1) = (1-mutation/2)*selected(1)+(mutation/2)*selected(2);
        moved(end) = (1-mutation/2)*selected(end)+(mutation/2)*selected(end-1);
        density = moved/sum(moved);
    end
end
figure('Color','w','Position',[100 100 1100 460]);
subplot(1,2,1); plot(traits,fitA,'LineWidth',2); hold on;
plot(traits,fitB,'LineWidth',2); grid on;
title('Ecological tradeoff'); xlabel('Sensory phenotype'); ylabel('Relative fitness');
legend('Habitat A','Habitat B','Location','north');
subplot(1,2,2);
plot(0:generations-1,trajectories(:,1),'LineWidth',2); hold on;
plot(0:generations-1,trajectories(:,2),'LineWidth',2); grid on;
title('Selection depends on habitat frequencies');
xlabel('Generation'); ylabel('Mean sensory phenotype'); ylim([0 1]);
legend('90% habitat A','50% A / 50% B','Location','best');
root = fileparts(fileparts(mfilename('fullpath')));
print(gcf,fullfile(root,'figures','demo2_matlab.png'),'-dpng','-r180');
fprintf('Final trait means: 90%% A %.3f, 50%% A %.3f\n',trajectories(end,1),trajectories(end,2));
