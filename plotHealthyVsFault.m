
%% plotHealthyVsFault.m
% PURPOSE: Overlay a HEALTHY run and a FAULTY run (same sea state) on the
% same plot, for heave and ptoPower, so you can visually SEE the PTO fault.

clear; clc;
thisFileFolder = fileparts(mfilename('fullpath'));
dataDir = fullfile(thisFileFolder, 'dataset_5hz');

% ---- 1) pick ONE sea state, compare healthy vs the most severe fault ----
% Update these two filenames to match real files in your dataset_5hz folder.
healthyFile = fullfile(dataDir, 'run011_healthy_sev100_Hs433_Tp1397.csv');
faultyFile  = fullfile(dataDir, 'run015_pto_damping_loss_sev020_Hs433_Tp1397.csv');

Th = readtable(healthyFile);   % healthy run table
Tf = readtable(faultyFile);    % faulty run table (severe: 20% damping remaining)

% ---- 2) plot heave comparison ----
figure('Name','Heave: Healthy vs Faulty PTO');
plot(Th.time_s, Th.heave_m, 'b-', 'LineWidth', 1.2); hold on;
plot(Tf.time_s, Tf.heave_m, 'r-', 'LineWidth', 1.2);
xlabel('Time (s)'); ylabel('Heave (m)');
legend('Healthy (100% damping)','Faulty (20% damping)');
title('Effect of PTO Damping Loss on Float Heave Motion');
grid on;

% ---- 3) plot PTO power comparison (most fault-sensitive signal) ----
figure('Name','PTO Power: Healthy vs Faulty PTO');
plot(Th.time_s, Th.ptoPower_W, 'b-', 'LineWidth', 1.2); hold on;
plot(Tf.time_s, Tf.ptoPower_W, 'r-', 'LineWidth', 1.2);
xlabel('Time (s)'); ylabel('PTO Power (W)');
legend('Healthy (100% damping)','Faulty (20% damping)');
title('Effect of PTO Damping Loss on Absorbed Power');
grid on;

% ---- 4) save both figures automatically into a 'figures' folder ----
figDir = fullfile(thisFileFolder, 'figures');
if ~exist(figDir,'dir'); mkdir(figDir); end
saveas(figure(1), fullfile(figDir,'heave_healthy_vs_fault.png'));
saveas(figure(2), fullfile(figDir,'ptopower_healthy_vs_fault.png'));
fprintf('Figures saved in: %s\n', figDir);
