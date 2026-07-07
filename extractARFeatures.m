%% extractARFeatures.m
% PURPOSE:
% Read each windowed CSV file, extract the heave signal, fit AR models,
% choose the best AR order using AIC, and save AR-based features.

clear; clc;                                                      % Clear workspace variables and clear command window

% ---- 1) folder where your windowed CSV files are stored ----
dataFolder = 'C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab\dataset_windows';  
% Full folder path containing all window CSV files created earlier

% ---- 2) AR model settings ----
maxOrder = 10;                                                   % Test AR orders from 1 up to 10
outFile = fullfile(dataFolder, 'ar_features.csv');               % Output CSV file where extracted AR features will be saved
Results = {};                                                    % Cell array to collect one result row per window file
rowIdx = 1;                                                      % Row counter for Results

% ---- 3) get a list of only the real window CSV files ----
fileList = dir(fullfile(dataFolder, 'win*.csv'));                % Pick only files starting with "win"
fileList = fileList(~strcmp({fileList.name}, 'window_index.csv')); 
% Extra safety: remove window_index.csv if it somehow matches

% ---- 4) check that files actually exist ----
if isempty(fileList)                                             % If no window files were found
    error('No CSV files found in folder: %s', dataFolder);       % Stop and show clear error message
end

% ---- 5) process each window CSV one by one ----
for k = 1:length(fileList)                                       % Loop through all window files

    filePath = fullfile(fileList(k).folder, fileList(k).name);   % Build the full path of the current CSV file

    opts = detectImportOptions(filePath);                        % Detect CSV import options automatically
    opts.VariableNamingRule = 'preserve';                        % Preserve original column names exactly as written in the CSV
    Twin = readtable(filePath, opts);                            % Read the CSV file into a table

    if k == 1                                                    % Only for the first file
        disp('Columns found in CSV:')                            % Print a message
        disp(Twin.Properties.VariableNames)                      % Show detected column names for debugging
    end

    colNames = Twin.Properties.VariableNames;                    % Get the actual column names of this file
    heaveIdx = find(strcmp(strtrim(colNames), 'heave_m'), 1);    % Locate the heave_m column safely
    fileName = fileList(k).name;                                 % Store the current file name as text

    if isempty(heaveIdx)                                         % If heave_m was not found
        fprintf('\nERROR in file: %s\n', filePath);              % Print the exact bad file path
        disp('Columns available in this file are:');             % Tell user which headers exist instead
        disp(colNames');                                         % Show the full list of imported headers
        error('heave_m column not found in this file.');         % Stop execution with a clear message
    end

    signal = double(Twin{:, heaveIdx});                          % Extract the heave_m column as a numeric vector
    signal = signal(:);                                          % Force column vector
    signal = signal(~isnan(signal));                              % Remove missing samples before AR fitting

    if numel(signal) < 3                                         % Need enough samples for any AR fit
        fprintf('Skipping %s because the heave signal is too short after cleaning.\n', fileName);
        continue;
    end

    signal = signal - mean(signal);                              % Remove the mean so AR model learns dynamics, not offset

    if std(signal) == 0                                          % Flat signals cannot support AR fitting
        fprintf('Skipping %s because the heave signal is constant after cleaning.\n', fileName);
        continue;
    end

    % ---- 6) parse metadata from filename ----
    tokens = regexp(fileName, ...
        'win\d+_(run\d+)_(.+)_sev(\d+)_Hs(\d+)_Tp(\d+)\.csv', ...
        'tokens', 'once');                                       % Extract runID, fault name, severity, Hs, and Tp from the file name

    if isempty(tokens)                                           % If filename does not match expected pattern
        fprintf('\nWARNING: Could not parse metadata from file name: %s\n', fileName); 
        runID = "unknown";                                       % Fallback placeholder for run ID
        faultName = "unknown";                                   % Fallback placeholder for fault type
        severity = NaN;                                          % Fallback placeholder for severity
        Hs = NaN;                                                % Fallback placeholder for Hs
        Tp = NaN;                                                % Fallback placeholder for Tp
    else
        runID = string(tokens{1});                               % Extract run ID text
        faultName = string(tokens{2});                           % Extract fault name text
        severity = str2double(tokens{3}) / 100;                  % Convert severity from integer like 080 to decimal 0.80
        Hs = str2double(tokens{4}) / 100;                        % Convert Hs from integer like 219 to 2.19 m
        Tp = str2double(tokens{5}) / 100;                        % Convert Tp from integer like 1192 to 11.92 s
    end

    % ---- 7) choose best AR order using AIC ----
    bestAIC = inf;                                               % Start with infinite AIC so any real model is better
    bestOrder = 0;                                               % Placeholder for best AR order
    bestCoeff = zeros(1, maxOrder);                              % Fixed-length coefficient vector with no NaNs
    bestResidualVar = NaN;                                       % Placeholder for best residual variance

    maxValidOrder = min(maxOrder, numel(signal) - 1);             % AR order must be smaller than the number of samples

    for p = 1:maxValidOrder                                      % Test AR(1), AR(2), ..., AR(maxValidOrder)
        try
            [arCoeff, noiseVar] = aryule(signal, p);             % Fit AR model of order p using Yule-Walker method

            if noiseVar <= 0 || isnan(noiseVar)                  % Skip invalid fits
                continue;
            end

            currentAIC = length(signal) * log(noiseVar) + 2 * p; % Compute Akaike Information Criterion

            if currentAIC < bestAIC                              % If this AR order is better than previous best
                bestAIC = currentAIC;                            % Save best AIC
                bestOrder = p;                                   % Save best AR order
                bestResidualVar = noiseVar;                      % Save best residual variance
                bestCoeff = zeros(1, maxOrder);                  % Reset coefficient vector
                bestCoeff(1:p) = -arCoeff(2:end);                % Store coefficients in standard AR form
            end

        catch ME                                                 % If AR fitting fails for any order
            fprintf('AR fitting failed for file %s at order %d: %s\n', fileName, p, ME.message);
        end
    end

    if bestOrder == 0                                            % If no valid AR fit was found
        fprintf('WARNING: No valid AR fit for %s; writing zeros.\n', fileName);
        bestResidualVar = 0;
    end

    % ---- 8) save results from this window into Results ----
    Results{rowIdx, 1} = fileName;                               % Save file name
    Results{rowIdx, 2} = char(faultName);                        % Save fault name as text
    Results{rowIdx, 3} = severity;                               % Save severity value
    Results{rowIdx, 4} = Hs;                                     % Save significant wave height
    Results{rowIdx, 5} = Tp;                                     % Save peak period
    Results{rowIdx, 6} = char(runID);                            % Save run ID
    Results{rowIdx, 7} = bestOrder;                              % Save chosen best AR order
    Results{rowIdx, 8} = bestResidualVar;                        % Save residual variance

    for j = 1:maxOrder                                           % Save all AR coefficients into separate columns
        Results{rowIdx, 8 + j} = bestCoeff(j);                   % ar1 goes to column 9, ar2 to 10, etc.
    end

    fprintf('Processing file %d/%d: %s | best AR order = %d\n', ...
        k, length(fileList), fileName, bestOrder);               % Print progress to command window

    rowIdx = rowIdx + 1;                                         % Move to next result row
end

% ---- 9) build output table column names ----
coeffNames = arrayfun(@(i) sprintf('ar%d', i), 1:maxOrder, 'UniformOutput', false); 
% Create names ar1, ar2, ..., ar10

varNames = [{'windowFile','faultName','severity','Hs','Tp','runID','bestOrder','residualVar'}, coeffNames];
% Combine metadata column names and AR coefficient names

FeatTable = cell2table(Results, 'VariableNames', varNames);      % Convert collected cell array into a MATLAB table
writetable(FeatTable, outFile);                                  % Save the final AR feature table as CSV

fprintf('Wrote %d AR-feature rows to %s\n', height(FeatTable), outFile); 
% Print how many rows were saved

fprintf('Example of chosen AR orders (first 5 rows):\n');        % Print short preview message
disp(FeatTable(1:min(5,height(FeatTable)), {'windowFile','bestOrder','residualVar'})); 
% Show first few rows so you can quickly verify output







%{
%% extractARFeatures.m
% PURPOSE:
% Create fixed-order AR(8) features for PTO-only fault diagnosis.
% This version reads each window CSV from dataset_windows,
% extracts PTO-related signals, fits AR(8) for each signal,
% and saves one row per window without NaN AR columns.
%
% INPUT FOLDER:
% C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab\dataset_windows
%
% OUTPUT FILE:
% C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab\dataset_windows\pto_ar_features.csv
%
% PTO-ONLY DESIGN:
% We do NOT use mooring-line tension signals because they are not available.
% We use the signals already present in your window files:
% heave_m, relDisp_m, relVel_mps, ptoForce_N, ptoPower_W
%
% IMPORTANT:
% This script uses fixed AR order = 8 to better match the paper.
% It does not search for best order.
% This avoids variable-length AR outputs and NaN padding.
%
% THE OUTPUT TABLE WILL INCLUDE:
% windowFile, faultName, severity, Hs, Tp, runID,
% plus AR coefficients for each signal:
% heave_ar1..heave_ar8
% relDisp_ar1..relDisp_ar8
% relVel_ar1..relVel_ar8
% ptoForce_ar1..ptoForce_ar8
% ptoPower_ar1..ptoPower_ar8

clear;
clc;

% ------------------------------------------------------------
% 1) Set folders using your exact project path
% ------------------------------------------------------------
thisFolder = 'C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab';
dataFolder = fullfile(thisFolder, 'dataset_windows');
outFile = fullfile(dataFolder, 'pto_ar_features.csv');

% ------------------------------------------------------------
% 2) Set the fixed AR order to match the paper style
% ------------------------------------------------------------
arOrder = 8;

% ------------------------------------------------------------
% 3) Find all window CSV files
% ------------------------------------------------------------
fileList = dir(fullfile(dataFolder, 'win*.csv'));

% Safety check
if isempty(fileList)
    error('No window CSV files found in: %s', dataFolder);
end

% ------------------------------------------------------------
% 4) Prepare storage for all extracted rows
% ------------------------------------------------------------
Results = {};
rowIdx = 1;

% ------------------------------------------------------------
% 5) Loop through each window file
% ------------------------------------------------------------
for k = 1:length(fileList)

    % Full path of the current window file
    filePath = fullfile(fileList(k).folder, fileList(k).name);

    % Detect CSV import options and preserve original column names
    opts = detectImportOptions(filePath);
    opts.VariableNamingRule = 'preserve';

    % Read the CSV file as a table
    T = readtable(filePath, opts);

    % Get the column names
    cols = T.Properties.VariableNames;

    % --------------------------------------------------------
    % 6) Find required columns safely
    % --------------------------------------------------------
    idxHeave = find(strcmpi(strtrim(cols), 'heave_m'), 1);
    idxRelDisp = find(strcmpi(strtrim(cols), 'relDisp_m'), 1);
    idxRelVel = find(strcmpi(strtrim(cols), 'relVel_mps'), 1);
    idxPtoForce = find(strcmpi(strtrim(cols), 'ptoForce_N'), 1);
    idxPtoPower = find(strcmpi(strtrim(cols), 'ptoPower_W'), 1);

    % Metadata columns
    idxFault = find(strcmpi(strtrim(cols), 'faultName'), 1);
    idxSeverity = find(strcmpi(strtrim(cols), 'severity'), 1);
    idxHs = find(strcmpi(strtrim(cols), 'Hs'), 1);
    idxTp = find(strcmpi(strtrim(cols), 'Tp'), 1);
    idxRun = find(strcmpi(strtrim(cols), 'runID'), 1);

    % Check that all required columns exist
    requiredIdx = [idxHeave, idxRelDisp, idxRelVel, idxPtoForce, idxPtoPower, idxFault, idxSeverity, idxHs, idxTp, idxRun];
    if any(cellfun(@isempty, num2cell(requiredIdx)))
        fprintf('Skipping file due to missing required columns: %s\n', fileList(k).name);
        continue;
    end

    % --------------------------------------------------------
    % 7) Extract signals and metadata
    % --------------------------------------------------------
    heave = double(T{:, idxHeave});
    relDisp = double(T{:, idxRelDisp});
    relVel = double(T{:, idxRelVel});
    ptoForce = double(T{:, idxPtoForce});
    ptoPower = double(T{:, idxPtoPower});

    faultName = string(T{1, idxFault});
    severity = double(T{1, idxSeverity});
    Hs = double(T{1, idxHs});
    Tp = double(T{1, idxTp});
    runID = double(T{1, idxRun});

    % --------------------------------------------------------
    % 8) Clean the signal vectors
    % --------------------------------------------------------
    % Remove missing values if any
    heave = heave(~isnan(heave));
    relDisp = relDisp(~isnan(relDisp));
    relVel = relVel(~isnan(relVel));
    ptoForce = ptoForce(~isnan(ptoForce));
    ptoPower = ptoPower(~isnan(ptoPower));

    % --------------------------------------------------------
    % 9) Fit a fixed AR(8) to each signal
    % --------------------------------------------------------
    % This helper function removes mean, fits AR(8), and returns 8 coeffs.
    heaveAR = fitFixedAR(heave, arOrder);
    relDispAR = fitFixedAR(relDisp, arOrder);
    relVelAR = fitFixedAR(relVel, arOrder);
    ptoForceAR = fitFixedAR(ptoForce, arOrder);
    ptoPowerAR = fitFixedAR(ptoPower, arOrder);

    % --------------------------------------------------------
    % 10) Build one result row
    % --------------------------------------------------------
    Results{rowIdx, 1} = fileList(k).name;
    Results{rowIdx, 2} = char(faultName);
    Results{rowIdx, 3} = severity;
    Results{rowIdx, 4} = Hs;
    Results{rowIdx, 5} = Tp;
    Results{rowIdx, 6} = runID;

    % Save heave AR coefficients
    for j = 1:arOrder
        Results{rowIdx, 6 + j} = heaveAR(j);
    end

    % Save relDisp AR coefficients
    baseCol = 6 + arOrder;
    for j = 1:arOrder
        Results{rowIdx, baseCol + j} = relDispAR(j);
    end

    % Save relVel AR coefficients
    baseCol = 6 + 2*arOrder;
    for j = 1:arOrder
        Results{rowIdx, baseCol + j} = relVelAR(j);
    end

    % Save ptoForce AR coefficients
    baseCol = 6 + 3*arOrder;
    for j = 1:arOrder
        Results{rowIdx, baseCol + j} = ptoForceAR(j);
    end

    % Save ptoPower AR coefficients
    baseCol = 6 + 4*arOrder;
    for j = 1:arOrder
        Results{rowIdx, baseCol + j} = ptoPowerAR(j);
    end

    % --------------------------------------------------------
    % 11) Print progress
    % --------------------------------------------------------
    fprintf('Processed %d/%d: %s\n', k, length(fileList), fileList(k).name);

    % Move to next output row
    rowIdx = rowIdx + 1;
end

% ------------------------------------------------------------
% 12) Build output column names
% ------------------------------------------------------------
baseNames = {'windowFile','faultName','severity','Hs','Tp','runID'};
sigNames = {'heave','relDisp','relVel','ptoForce','ptoPower'};

coeffNames = {};
for s = 1:length(sigNames)
    for j = 1:arOrder
        coeffNames{end+1} = sprintf('%s_ar%d', sigNames{s}, j);
    end
end

varNames = [baseNames, coeffNames];

% ------------------------------------------------------------
% 13) Convert to table and save
% ------------------------------------------------------------
FeatTable = cell2table(Results, 'VariableNames', varNames);
writetable(FeatTable, outFile);

% ------------------------------------------------------------
% 14) Final messages
% ------------------------------------------------------------
fprintf('\nWrote %d rows to %s\n', height(FeatTable), outFile);
disp(FeatTable(1:min(5,height(FeatTable)), 1:12));

% ------------------------------------------------------------
% Local function: fixed AR fitting
% ------------------------------------------------------------
function coeffs = fitFixedAR(x, p)
    % Remove mean so AR learns the dynamics, not the offset
    x = x(:);
    x = x(~isnan(x));
    x = x - mean(x);

    % If the signal is too short, return zeros
    if length(x) <= p + 1
        coeffs = zeros(1, p);
        return;
    end

    % Fit AR model using Yule-Walker method
    [a, ~] = aryule(x, p);

    % Convert from aryule format to standard AR coefficients
    coeffs = -a(2:end);

    % Force row vector
    coeffs = coeffs(:).';
end
%}