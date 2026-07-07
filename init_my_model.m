% init_my_model.m - Option 3: drag takes priority when both are 1
sv_b_dragBody_flag  = 1;
sv_b_hydroBody_flag = 0;

sv_b_dragBody  = Simulink.VariantExpression('sv_b_dragBody_flag==1');
sv_b_hydroBody = Simulink.VariantExpression('sv_b_hydroBody_flag==1 && sv_b_dragBody_flag==0');
% add to init_my_model.m (or run manually)
% flags (set only one =1 to pick the variant, or use tie-breaker)
sv_b_ME_flag     = 1;    % 1 = ME on, 0 = ME off (set as needed)
% create VariantExpression objects with the names expected by the blocks
sv_b_MEOn  = Simulink.VariantExpression('sv_b_ME_flag==1');
sv_b_MEOff = Simulink.VariantExpression('sv_b_ME_flag==0');
