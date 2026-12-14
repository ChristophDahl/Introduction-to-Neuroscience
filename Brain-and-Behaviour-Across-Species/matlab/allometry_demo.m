% Illustrative brain-body power laws; NOT empirical measurements.
% MATLAB R2020a, no additional toolboxes required.
clear; close all; clc;
exponents = [1, 0.75];
body = logspace(0,2,150); % relative body mass
figure('Color','w'); hold on;
for k=1:numel(exponents)
    b = exponents(k);
    brain = body.^b;
    if k==1, style='--'; else, style='-'; end
    loglog(body,brain,style,'LineWidth',2);
    fprintf('b=%.2f: 10x body mass -> %.3fx brain mass\n', b, 10^b);
end
xlabel('Body mass (relative units)'); ylabel('Brain mass (relative units)');
title('Illustrative allometric scaling');
legend('b = 1','b = 0.75','Location','northwest');
set(gca,'FontName','Arial','FontSize',11,'TickDir','out'); box off;
[here,~,~]=fileparts(mfilename('fullpath'));
print(gcf,fullfile(here,'..','figures','allometry_demo_matlab.png'),'-dpng','-r180');
