%% windowRuns.m
% PURPOSE: Slice each cleaned 5 Hz run into many overlapping windows.
% This turns 25 long runs into hundreds of short labeled training samples.

clear; clc;
thisFileFolder = fileparts(mfilename('fullpath'));
srcDir = fullfile(thisFileFolder, 'dataset_5hz');
outDir = fullfile(thisFileFolder, 'dataset_windows');
if ~exist(outDir,'dir'); mkdir(outDir); end

% ---- settings you can tune ----
winLenSec   = 60;   % each window = 60 seconds of data
overlapPct  = 50;   % 50% overlap between consecutive windows
fs          = 5;    % sampling rate after downsampling (Hz)
winLenPts   = winLenSec * fs;              % points per window (60*5 = 300)
stepPts     = round(winLenPts * (1 - overlapPct/100));  % how far to slide each time

files = dir(fullfile(srcDir, 'run*.csv'));
if isempty(files); error('No run*.csv files found in %s', srcDir); end

windowID = 0;
allWindowsIndex = {};  % will record which window came from which run (for traceability)

for k = 1:numel(files)
    T = readtable(fullfile(files(k).folder, files(k).name));
    nRows = height(T);

    % slide the window across the run
    startIdx = 1;
    while startIdx + winLenPts - 1 <= nRows
        endIdx = startIdx + winLenPts - 1;
        Twin = T(startIdx:endIdx, :);   % one window = one training sample

        windowID = windowID + 1;
        outName = sprintf('win%04d_%s', windowID, files(k).name);
        writetable(Twin, fullfile(outDir, outName));

        allWindowsIndex(end+1,:) = {outName, files(k).name, startIdx, endIdx}; %#ok

        startIdx = startIdx + stepPts;  % slide forward
    end
end

% save an index file so you always know which window came from which run
IndexTable = cell2table(allWindowsIndex, ...
    'VariableNames', {'windowFile','sourceRun','startRow','endRow'});
writetable(IndexTable, fullfile(outDir, 'window_index.csv'));

fprintf('Created %d windows (%.0f s each, %.0f%% overlap) from %d runs.\n', ...
    windowID, winLenSec, overlapPct, numel(files));