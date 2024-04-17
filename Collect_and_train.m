% Adatok betöltése
clear;
close all;
initpoints=10;


X_train=zeros(4,90*initpoints);
Y_train=zeros(4,90*initpoints);




for i =1:initpoints
theta1v=0;
theta2v=0;
theta1=0+(pi/9)*i;
theta2=0+(pi/9)*i;

initcond=[theta1 theta1v theta2 theta2v]; 

data=simulate_once(initcond);

X_train(:,1+(i-1)*(size(data,2)-1):i*(size(data,2)-1)) = data(:, 1:size(data,2)-1);
Y_train(:, 1+(i-1)*(size(data,2)-1):i*(size(data,2)-1))=data(:, 2:size(data,2)); % Az állapotok eltolva egy időegységgel

% LSTM modell létrehozása
end


input_size = size(X_train, 1); % Az állapotvektor mérete
num_hidden_units = 128; % Rejtett egységek száma
output_size = size(X_train, 1); % Az oszlopvektor mérete megegyezik az állapotvektor méretével
layers = [ 
    sequenceInputLayer(input_size)
    lstmLayer(num_hidden_units)
    fullyConnectedLayer(output_size)];


X_train=X_train';
Y_train=Y_train';
Long=size(X_train,1);


X_val=X_train(floor(0.8*Long):Long,:);
Y_val=X_train(floor(0.8*Long):Long,:);
X_train=X_train(1:floor(0.8*Long),:);
Y_train=Y_train(1:floor(0.8*Long),:);


% Tanítási beállítások
options = trainingOptions("adam", ...
    MaxEpochs=500, ...
    MiniBatchSize=10,...
    ValidationData={X_val,Y_val},...
    ValidationPatience=5,...
    OutputNetwork="best-validation-loss",...
    Plots="training-progress", ...
    Verbose=false);


% LSTM modell tanítása


netLSTM = trainnet(X_train, Y_train, layers,"mse",options);

summary(netLSTM);





