
%% Simulation Data
simu = simulationClass();             
simu.simMechanicsFile = 'RM3MoorDyn.slx';       % WEC-Sim Model File
simu.mode = 'accelerator';
simu.explorer = 'off';
simu.rampTime = 100;
simu.endTime = 2000;                       
simu.dt = 0.01;
simu.cicDt = 0.05;

%% Wave Information
% % IrrRegular Waves  
waves = waveClass('irregular');
Hs = 2.0;                 % significant wave height [m]
Tp = 8.0;                 % peak period [s]
waves.height = Hs;
waves.period = Tp;
waves.spectrumType = 'JS';  % PM-Pierson–Moskowitz JS-JONSWAP 
waves.gamma = 3.3;          % Common default JONSWAP peak factor
% User-Defined Time-Series
%waves = waveClass('elevationImport');           % Create the Wave Variable and Specify Type
%waves.elevationFile = 'etaData.mat';            % Name of User-Defined Time-Series File [:,2] = [time, eta]
%waves.waterDepth = 70;

%% Body Data
% Float
body(1) = bodyClass('C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\examples\RM3\hydroData\rm3.h5');
body(1).geometryFile = '../../_Common_Input_Files/RM3/geometry/float.stl';
body(1).mass = 'equilibrium';
body(1).inertia = [20907301 21306090.66 37085481.11];

% Spar/Plate
body(2) = bodyClass('C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\examples\RM3\hydroData\rm3.h5');
body(2).geometryFile = '../../_Common_Input_Files/RM3/geometry/plate.stl';
body(2).mass = 'equilibrium';
body(2).inertia = [94419614.57 94407091.24 28542224.82];
body(2).initial.displacement = [0 0 -0.21];     % Initial Displacement

%% PTO and Constraint Parameters
% Floating (3DOF) Joint
constraint(1) = constraintClass('Constraint1'); 
constraint(1).location = [0 0 0];    

% Translational PTO
pto(1) = ptoClass('PTO1');              	
pto(1).stiffness=0;                             	
pto(1).damping=1200000;                       	
pto(1).location = [0 0 0];     

%% Mooring
% Moordyn
mooring(1) = mooringClass('mooring');           % Initialize mooringClass
mooring(1).moorDyn = 1;                         % Initialize MoorDyn                                                                    
mooring(1).moorDynLines = 6;                    % Specify number of lines
mooring(1).moorDynNodes(1:3) = 16;              % Specify number of nodes per line
mooring(1).moorDynNodes(4:6) = 6;               % Specify number of nodes per line
mooring(1).initial.displacement = [0 0 -21.29-.21]; % Initial Displacement (body cg + body initial displacement)

% define fault parameters (ensure these exist)
faultName = 'pto_damping_loss';
severity  = 0.5;

% apply fault
pto = injectFault(pto, faultName, severity);