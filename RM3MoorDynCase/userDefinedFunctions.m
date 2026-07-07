%Example of user input MATLAB file for post processing

%Plot wave surface elevation
% Custom plotting disabled for thesis workflow waves.plotElevation(simu.rampTime);

%Plot heave response for body 1
% Custom plotting disabled for thesis workflow output.plotResponse(1,3);

%Plot heave response for body 2
% Custom plotting disabled for thesis workflow output.plotResponse(2,3);

%Plot heave forces for body 1
% Custom plotting disabled for thesis workflow output.plotForces(1,3);

%Plot pitch moments for body 2
% Custom plotting disabled for thesis workflow output.plotForces(2,5);

%Plot fairlead tensions from MoorDyn
% Custom plotting disabled for thesis workflowfigure()
% Custom plotting disabled for thesis workflow plot(output.moorDyn.Lines.Time, output.moorDyn.Lines.FairTen4)
% Custom plotting disabled for thesis workflowhold on
% Custom plotting disabled for thesis workflow%plot(output.moorDyn.Lines.Time, output.moorDyn.Lines.FairTen5,'--')
% Custom plotting disabled for thesis workflow %plot(output.moorDyn.Lines.Time, output.moorDyn.Lines.FairTen6,'-.')
% Custom plotting disabled for thesis workflow xlabel('Time (s)')
% Custom plotting disabled for thesis workflow ylabel('Fairlead Tension (N)')
% Custom plotting disabled for thesis workflow legend('FairTen 4', 'FairTen 5', 'FairTen 6')
