% LSTM modell kiértékelése a tesztelési adatokon
function [prederror,test,pred]=Pred(finalstate,netLSTM)
initcond=finalstate;
Y_test=simulate_once(initcond);
Y_test=Y_test';
S=size(Y_test,1);
Y_pred=zeros(S,4);
C=zeros(S,4);
netLSTM=resetState(netLSTM);
Y_pred(1,:)=initcond;
prederror=0;
    for t=2:S
        [Y_pred(t,:),state]=predict(netLSTM,Y_pred(t-1,:));
        netLSTM.State=state;
    
    end
Y_pred=Y_pred';
Y_test=Y_test';

C=Y_test(:,:)-Y_pred(:,:);
C=C.^2;
prederror=sum(C(:));
test=Y_test;
pred=Y_pred;
end

