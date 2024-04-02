N=5;
netNFIR=feedforwardnet([N*4],'trainrp');
netNFIR.layers{end}.size=4;




data=sols.y(:,1:S/2);
maradek=mod(S/2-1,N);

if maradek==0
else
    data=data(:,1:S/2-maradek);

end
Y_data=data(:,N+1:size(data,2));
temp=[];
X_data=[];
for i=1:size(Y_data,2)
    for j=i:i+N-1
        temp=vertcat(temp,data(:,j));
    end
    X_data=horzcat(X_data,temp);
    temp=[];
end



data_test=sols.y(:,S/2:end);
maradek=mod(S/2-1,N);
if maradek==0
else
    data_test=data_test(:,1:end-maradek);

end
Y_test=data_test(:,N+1:size(data_test,2));
temp=[];
X_test=[];
for i=1:size(Y_data,2)
    for j=i:i+N-1
        temp=vertcat(temp,data_test(:,j));
    end
    X_test=horzcat(X_test,temp);
    temp=[];
end






[trainInd, valInd] = dividerand(size(X_data, 2), 0.6, 0.4);

X_train = X_data(:, trainInd);
Y_train = Y_data(:, trainInd);
X_val = X_data(:, valInd);
Y_val = Y_data(:, valInd);

netNFIR.divideFcn = 'divideind';
netNFIR.divideParam.trainInd = trainInd;
netNFIR.divideParam.valInd = valInd;

options = trainingOptions('adam', ...
    'MaxEpochs', 2000, ...
    'MiniBatchSize', 10);

netNFIR=train(netNFIR,X_data,Y_data, [], [], [], [], [], [], [], options);



