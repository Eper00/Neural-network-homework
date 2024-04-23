clear;
mappoints=10;
Errors=zeros(1,mappoints);

initpoints=zeros(2,mappoints);

for i=1:mappoints
init=[rand*pi-pi/2,0,rand*pi-pi/2,0];
initpoints(1,i)=init(1);
initpoints(2,i)=init(3);


[net,final]=Collect_and_train(init);
[preder,~,~]=Pred(final,net);
Errors(1,i)=preder;
clear  net preder;
end
grid on;
Matrix=[];
Matrix(1,:)=initpoints(1,:);
Matrix(2,:)=initpoints(2,:);
Matrix(1,:)=Matrix(1,:)*180/pi;
Matrix(2,:)=Matrix(2,:)*180/pi;
Matrix(3,:)=Errors;



%%
columnselected=5;

Matrix(1,:)=Matrix(1,:)*pi/180;
Matrix(2,:)=Matrix(2,:)*pi/180;
Visu([Matrix(1,columnselected),0,Matrix(2,columnselected),0])
plot3(Matrix(1,:),Matrix(2,:),Matrix(3,:),'o');
grid on;
