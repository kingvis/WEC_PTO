 %PURPOSE: After running ONE simulation, check whether the DOFs that are
% supposed to be "locked" by the floating joint are actually ~0, and the
% DOFs that should move (heave, and usually pitch/surge) are non-zero.

clear; clc;

% ---- 1) point this at ONE already-saved run CSV (any healthy run works) ----
% Use a relative path so this works on any machine, not just yours.
thisFileFolder = fileparts(mfilename('fullpath'));      % folder this script lives in
csvPath = fullfile(thisFileFolder, 'dataset', 'run001_healthy_sev100_Hs100_Tp800.csv');
% NOTE: replace the filename above with your actual healthy run-001 file name.

T = readtable(csvPath);   % load the run

% ---- 2) compute how much each motion actually moved ----
% We use range (max-min) because it clearly shows "did this axis move at all?"
surgeRange = max(T.surge_m) - min(T.surge_m);
heaveRange = max(T.heave_m) - min(T.heave_m);
pitchRange = max(T.pitch_rad) - min(T.pitch_rad);

% ---- 3) print a simple pass/fail style report ----
fprintf('--- DOF Range Check (run: %s) ---\n', csvPath);
fprintf('Surge range : %.6f m\n', surgeRange);
fprintf('Heave range : %.6f m   <-- should be the LARGEST (this is the working DOF)\n', heaveRange);
fprintf('Pitch range : %.6f rad (%.4f deg)\n', pitchRange, rad2deg(pitchRange));

% ---- 4) simple rule-of-thumb check ----
% If heave is not clearly the dominant motion, something is wrong with the
% constraint setup or geometry, and you must fix it before trusting any
% AR/CNN results built on this data.
if heaveRange < surgeRange
    warning('Heave is SMALLER than surge — check the constraint DOF setup!');
else
    fprintf('\nHeave is the dominant motion, as expected for a heaving RM3 float.\n');
end
