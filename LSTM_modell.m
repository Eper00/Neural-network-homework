% Adatok betöltése


X_train = sols.y(:, 1:floor(0.6*S/2));
X_val=sols.y(:, 1:floor(0.4*S/2));
Y_val=sols.y(:,2:floor(0.4*S/2)+1);
Y_train = sols.y(:, 2:floor(0.6*S/2) + 1); % Az állapotok eltolva egy időegységgel

% LSTM modell létrehozása
input_size = size(sols.y, 1); % Az állapotvektor mérete
num_hidden_units = 10; % Rejtett egységek száma
num_classes = size(sols.y, 1); % Az oszlopvektor mérete megegyezik az állapotvektor méretével
layers = [ ...
    sequenceInputLayer(input_size)
    
    fullyConnectedLayer(num_classes)
    regressionLayer];

% Tanítási beállítások
options = trainingOptions('adam', ...
    'MaxEpochs', 2000, ...
    'MiniBatchSize', 10, ...
    'ValidationData', {X_val,Y_val},...
    'Verbose', false, ...
    'Plots', 'training-progress');

% LSTM modell tanítása
netLSTM = trainNetwork(X_train, Y_train, layers, options);

% Tesztelési adatok és címkék elkészítése
X_test = sols.y(:, floor(S/2)+1:end-1);
Y_test = sols.y(:, floor(S/2)+2:end);




