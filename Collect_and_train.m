% Adatok betöltése
function [netLSTM,finalstate] =Collect_and_train(init)
data=Simulate_once(init);


X_train=data(:,1:end-1)';
Y_train=data(:,2:end)';
num_hidden_units=488;
section_depth=2;
mini_batch_size=68080;




input_size = size(X_train, 2); % Az állapotvektor mérete
output_size = size(X_train, 2); % Az oszlopvektor mérete megegyezik az állapotvektor méretével

layers = sequenceInputLayer(input_size);
for i = 1:section_depth
    layers = [layers;lstmLayer(num_hidden_units,OutputMode="sequence")];
end


layers = [ 
    layers
    fullyConnectedLayer(output_size)];

% Tanítási beállítások
options = trainingOptions("adam", ...
    InitialLearnRate=0.01,...
    MaxEpochs=200, ...
    MiniBatchSize=mini_batch_size,...
    Verbose=false, ...
    Plots="training-progress");

netLSTM = trainnet(X_train,Y_train,layers,"mse",options);
finalstate=data(:,end);





