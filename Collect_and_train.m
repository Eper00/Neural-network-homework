% Adatok betöltése
function [netLSTM,finalstate]=Collect_and_Train(init)

initpoints=1;
X_train=cell(initpoints,1);
Y_train=cell(initpoints,1);






data=simulate_once(init)';

X_train{1}=data(1:end-1,:);
Y_train{1}=data(2:end,:);


% Az állapotok eltolva egy időegységgel

% LSTM modell létrehozása
input_size = size(X_train{1}, 2); % Az állapotvektor mérete
num_hidden_units = 250; % Rejtett egységek száma
output_size = size(X_train{1}, 2); % Az oszlopvektor mérete megegyezik az állapotvektor méretével
layers = [ 
    sequenceInputLayer(input_size)
    lstmLayer(num_hidden_units)
    fullyConnectedLayer(output_size)];






% Tanítási beállítások
options = trainingOptions("adam", ...
    MaxEpochs=100, ...
    MiniBatchSize=10,...
    Verbose=false);


% LSTM modell tanítása


netLSTM = trainnet(X_train, Y_train, layers,"mse",options);
finalstate=X_train{1}(end,:);

end



