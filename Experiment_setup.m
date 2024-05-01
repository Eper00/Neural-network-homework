function [X_train,Y_train,layers,options] = Experiment_setup(params)

init=[pi/3,0,pi/3,0];

data=Simulate_once(init);


X_train=data(:,1:end-1);
Y_train=data(:,2:end);


section_depth=params.section_depth;
num_hidden_units = params.num_hidden_units;
mini_batch_size=params.mini_batch_size;

input_size = size(X_train, 1); 
output_size = size(X_train, 1);


layers = sequenceInputLayer(input_size);
for i = 1:section_depth
    layers = [layers;lstmLayer(num_hidden_units,OutputMode="sequence")];
end


layers = [ 
    layers
    fullyConnectedLayer(output_size)
    regressionLayer()];

% Tanítási beállítások
options = trainingOptions("adam", ...
    MaxEpochs=200, ...
    MiniBatchSize=mini_batch_size,...
    ValidationFrequency=1,...
    Verbose=false, ...
    Plots="training-progress");

end

