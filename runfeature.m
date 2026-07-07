% runfeatures_physical_fixed2.m
clear; clc;

dataDir = 'C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab\dataset';
outFile = 'physical_features.csv';
cutTime = 500;

rmsv = @(x) sqrt(mean(x.^2));
ppv  = @(x) max(x) - min(x);
maxabsv = @(x) max(abs(x));

files = dir(fullfile(dataDir, 'run*.csv'));

if isempty(files)
    error('No run*.csv files found in %s', dataDir);
end

F = struct();
idx = 0;

for k = 1:numel(files)
    thisFile = fullfile(files(k).folder, files(k).name);

    if contains(lower(files(k).name), 'feature')
        continue;
    end

    opts = detectImportOptions(thisFile, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    T = readtable(thisFile, opts);

    vars = T.Properties.VariableNames;

    req = {'time_s','heave_m','relDisp_m','relVel_mps','ptoForce_N','ptoPower_W', ...
           'faultName','severity','Hs','Tp','runID'};

    if ~all(ismember(req, vars))
        warning('%s skipped: missing required columns. Headers: %s', ...
            files(k).name, strjoin(vars, ', '));
        continue;
    end

    T = T(T.time_s >= cutTime, :);
    if isempty(T)
        continue;
    end

    idx = idx + 1;

    F(idx).fileName  = string(files(k).name);
    F(idx).faultName = string(T.faultName(1));
    F(idx).severity  = T.severity(1);
    F(idx).Hs        = T.Hs(1);
    F(idx).Tp        = T.Tp(1);
    F(idx).runID     = string(T.runID(1));

    signals = {
        'heave',    T.heave_m
        'relDisp',  T.relDisp_m
        'relVel',   T.relVel_mps
        'ptoForce', T.ptoForce_N
        'ptoPower', T.ptoPower_W
    };

    for s = 1:size(signals,1)
        base = signals{s,1};
        x = signals{s,2};

        F(idx).([base '_mean'])   = mean(x);
        F(idx).([base '_std'])    = std(x);
        F(idx).([base '_rms'])    = rmsv(x);
        F(idx).([base '_pp'])     = ppv(x);
        F(idx).([base '_maxabs']) = maxabsv(x);

        x0 = x - mean(x);
        N = numel(x0);
        if N > 1
            Xf = fft(x0);
            P2 = abs(Xf/N).^2;
            P1 = P2(1:floor(N/2)+1);
            F(idx).([base '_specEnergy']) = sum(P1);
        else
            F(idx).([base '_specEnergy']) = NaN;
        end
    end
end

if idx == 0
    error('No usable files processed.');
end

FeatTable = struct2table(F);
FeatTable = sortrows(FeatTable, {'Hs','Tp','severity'}, {'ascend','ascend','descend'});
writetable(FeatTable, outFile);

fprintf('Wrote %d feature rows to %s\n', idx, outFile);
disp(FeatTable(:, {'runID','faultName','severity','Hs','Tp', ...
    'relVel_rms','ptoForce_rms','ptoPower_rms'}));