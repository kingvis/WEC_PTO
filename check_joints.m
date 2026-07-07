% check_joints.m
% Load the Simulink model and list the joint blocks and their types.
try
    modelName = 'RM3';
    load_system(modelName);
    fprintf('Successfully loaded model: %s\n', modelName);
    
    % Find all blocks in the model, following library links
    all_blocks = find_system(modelName, 'LookUnderMasks', 'all', 'FollowLinks', 'on');
    fprintf('Total blocks found (with FollowLinks): %d\n', numel(all_blocks));
    
    % Print blocks with "Joint", "PTO", "Constraint", or "Body" in their path
    for i = 1:numel(all_blocks)
        block = all_blocks{i};
        
        % Skip the top-level model block diagram itself
        if strcmp(block, modelName)
            continue;
        end
        
        % Safely query BlockType
        type = get_param(block, 'BlockType');
        
        % Print if it's a joint or if its path contains keywords
        if contains(lower(block), 'joint') || contains(lower(block), 'pto') || contains(lower(block), 'constraint') || contains(lower(type), 'joint')
            fprintf('Block: %s | Type: %s\n', block, type);
        end
    end
    
    close_system(modelName, 0);
catch ME
    fprintf('Error occurred: %s\n', ME.message);
end
