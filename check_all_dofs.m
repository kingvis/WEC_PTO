% check_all_dofs.m
% Load RM3, set a very short simulation time, run it, and check the range of motion for all 6 DOFs of both bodies.

% 1. Set global parameters for the input file to read
global Hs Tp faultName severity
Hs = 2.0;
Tp = 8.0;
faultName = 'healthy';
severity = 1.0;

% 2. Run WEC-Sim prep and simulation
try
    % Load wecSimInputFile, but override simulation end time to be short (e.g., 50 s) for speed
    wecSimInputFile;
    simu.endTime = 50;  % short simulation for quick check
    simu.explorer = 'off'; % turn off GUI explorer
    
    % Run WEC-Sim
    wecSim;
    
    % 3. Check Float (Body 1) and Spar (Body 2) positions
    % position is [time x 6] array: surge, sway, heave, roll, pitch, yaw
    pos1 = output.bodies(1).position;
    pos2 = output.bodies(2).position;
    
    dof_names = {'Surge (x)', 'Sway (y)', 'Heave (z)', 'Roll (rx)', 'Pitch (ry)', 'Yaw (rz)'};
    units = {'m', 'm', 'm', 'rad', 'rad', 'rad'};
    
    fprintf('\n================== 6-DOF MOTION ANALYSIS ==================\n');
    fprintf('%-12s | %-20s | %-20s\n', 'DOF', 'Float (Body 1) Range', 'Spar (Body 2) Range');
    fprintf('%s\n', repmat('-', 1, 60));
    
    for i = 1:6
        r1 = max(pos1(:,i)) - min(pos1(:,i));
        r2 = max(pos2(:,i)) - min(pos2(:,i));
        fprintf('%-12s | %9.6f to %9.6f (%5.2e %s) | %9.6f to %9.6f (%5.2e %s)\n', ...
            dof_names{i}, min(pos1(:,i)), max(pos1(:,i)), r1, units{i}, ...
            min(pos2(:,i)), max(pos2(:,i)), r2, units{i});
    end
    fprintf('============================================================\n');
    
    % 4. Verify relative motions
    % Since float is constrained to slide along the spar in heave:
    % relative surge, sway, roll, pitch, yaw should be very close to zero in local coordinates.
    % Let's print the max absolute relative difference in pitch and surge
    relSurge = max(abs(pos1(:,1) - pos2(:,1)));
    relSway  = max(abs(pos1(:,2) - pos2(:,2)));
    relRoll  = max(abs(pos1(:,4) - pos2(:,4)));
    relPitch = max(abs(pos1(:,5) - pos2(:,5)));
    relYaw   = max(abs(pos1(:,6) - pos2(:,6)));
    
    fprintf('\n--- Max Absolute Relative Displacement/Rotation between Float and Spar ---\n');
    fprintf('Relative Surge : %.6f m\n', relSurge);
    fprintf('Relative Sway  : %.6f m\n', relSway);
    fprintf('Relative Roll  : %.6f rad\n', relRoll);
    fprintf('Relative Pitch : %.6f rad\n', relPitch);
    fprintf('Relative Yaw   : %.6f rad\n', relYaw);
    
catch ME
    fprintf('Error running WEC-Sim: %s\n', ME.message);
end
