% Adatok betöltése
clear;
close all;
initpoints=1;


X_train=cell(initpoints,1);
Y_train=cell(initpoints,1);




for i =1:initpoints
theta1v=0;
theta2v=0.5;
theta1=0+(pi/3)*i;
theta2=0+(pi/3)*i;

initcond=[theta1 theta1v theta2 theta2v]; 

data=simulate_once(initcond)';

X_train{i}=data(1:end-1,:);
Y_train{i}=data(2:end,:);


% Az állapotok eltolva egy időegységgel

% LSTM modell létrehozása
end


input_size = size(X_train{1}, 2); % Az állapotvektor mérete
num_hidden_units = 250; % Rejtett egységek száma
output_size = size(X_train{1}, 2); % Az oszlopvektor mérete megegyezik az állapotvektor méretével
layers = [ 
    sequenceInputLayer(input_size)
    lstmLayer(num_hidden_units)
    fullyConnectedLayer(output_size)];






% Tanítási beállítások
options = trainingOptions("adam", ...
    MaxEpochs=500, ...
    MiniBatchSize=10,...
    Plots="training-progress", ...
    Verbose=false);


% LSTM modell tanítása


netLSTM = trainnet(X_train, Y_train, layers,"mse",options);
finalstate=X_train{1}(end,:);





