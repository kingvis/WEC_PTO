%% downsampleRuns.m
% Clean every raw WEC-Sim run so it is ready for machine learning:
%   1) drop the first 500 s  (start-up transient)
%   2) downsample to 5 Hz    (keep evenly spaced rows)
%
% Reads : dataset\*.csv       (raw runs from runBatch; ~10 Hz, 0-2000 s)
% Writes: dataset_5hz\*.csv   (cleaned; 500-2000 s, 5 Hz, same file names)
%
% Label columns (faultName, severity, Hs, Tp, runID) are preserved
% automatically, because we keep whole rows (not just single signals).
 
clear; clc;
 
% -------- settings you can change --------
srcDir     = 'dataset';        % folder with the raw CSVs
outDir     = 'dataset_5hz';    % folder for the cleaned CSVs
cutTime    = 500;              % seconds to discard at the start
targetHz   = 5;                % desired sampling rate
resetClock = false;            % true -> make each file's time start at 0
combineAll = true;             % true -> also write one stacked file for ML
% -----------------------------------------
 
if ~exist(outDir, 'dir'); mkdir(outDir); end
 
% Only process proper run files (run*.csv). This ignores strays such as
% rm3_results.csv or a previously written all_runs_5hz.csv.
files = dir(fullfile(srcDir, 'run*.csv'));
if isempty(files)
    error('No run*.csv files found in "%s". Check the srcDir setting.', srcDir);
end
 
fprintf('Cleaning %d files: drop first %d s, downsample to %d Hz\n\n', ...
        numel(files), cutTime, targetHz);
 
allClean = [];   % will hold every cleaned row (for the optional combined file)
 
for k = 1:numel(files)
    fpath = fullfile(files(k).folder, files(k).name);
    T = readtable(fpath);
 
    % ---- find the time column (handles time_s / t / time) ----
    timeVar = '';
    for cand = {'time_s','t','time'}
        if ismember(cand{1}, T.Properties.VariableNames)
            timeVar = cand{1}; break;
        end
    end
    if isempty(timeVar)
        warning('%s: no time column (time_s/t/time) - skipped.', files(k).name);
        continue;
    end
 
    % ---- 1) drop the first 500 s ----
    T = T(T.(timeVar) >= cutTime, :);
    if isempty(T)
        warning('%s: nothing left after the %d s cut - skipped.', files(k).name, cutTime);
        continue;
    end
 
    % ---- work out the original sampling rate from the time column ----
    dt     = median(diff(T.(timeVar)));         % seconds between rows
    origHz = 1 / dt;
    factor = max(1, round(origHz / targetHz));  % keep every 'factor'-th row
 
    % ---- 2) downsample: keep evenly spaced rows ----
    T = T(1:factor:end, :);
 
    % ---- optional: restart the clock at 0 ----
    if resetClock
        tv = T.(timeVar);
        T.(timeVar) = tv - tv(1);
    end
 
    % ---- save the cleaned file ----
    outPath = fullfile(outDir, files(k).name);
    writetable(T, outPath);
 
    fprintf('  %-48s %4.1f Hz -> %d Hz | %5d rows\n', ...
            files(k).name, origHz, round(origHz/factor), height(T));
 
    if combineAll
        allClean = [allClean; T]; %#ok<AGROW>
    end
end
 
% ---- optional: one big table ready to feed the model ----
if combineAll && ~isempty(allClean)
    writetable(allClean, fullfile(outDir, 'all_runs_5hz.csv'));
    fprintf('\nCombined file written: %s\\all_runs_5hz.csv  (%d rows total)\n', ...
            outDir, height(allClean));
end
 
fprintf('\nDone. Cleaned files are in "%s\\".\n', outDir);
 