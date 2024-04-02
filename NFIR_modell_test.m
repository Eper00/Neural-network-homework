
Y_pred=zeros(4,size(X_test,2));
Test=X_test(:,1);
Err=0;
Errors=zeros(1,size(Y_pred,2));

for i =1:size(X_test,2)
    Y_pred(:,i)=sim(netNFIR,Test);
    Test(1:end-4,1)=Test(5:end,1);
    Test(end-3:end,1)=Y_pred(:,i);
    
end


for i = 1:size(Y_pred, 2)
   x_11 = L_1 * sin(Y_test(3, i));
    y_11 = -L_1 * cos(Y_test(3, i));
    x_21 = L_1 * sin(Y_test(3, i)) + L_2 * sin(Y_test(1, i));
    y_21 = -L_1 * cos(Y_test(3, i)) - L_2 * cos(Y_test(1, i));


    x_12 = L_1 * sin(Y_pred(3, i));
    y_12 = -L_1 * cos(Y_pred(3, i));
    x_22 = L_1 * sin(Y_pred(3, i)) + L_2 * sin(Y_pred(1, i));
    y_22 = -L_1 * cos(Y_pred(3, i)) - L_2 * cos(Y_pred(1, i));





    
    plot(x_11, y_11, 'ro', 'MarkerSize', m_1*10, 'MarkerFaceColor', 'r');
    hold on;
    plot([0, x_11], [0, y_11], 'r-');
    plot(x_21, y_21, 'go', 'MarkerSize', m_2*10, 'MarkerFaceColor', 'r');
    plot([x_11, x_21], [y_11, y_21], 'r');
 
    plot(x_12, y_12, 'ro', 'MarkerSize', m_1*10, 'MarkerFaceColor',  [0.5 0 0.5]);
    hold on;
    plot([0, x_12], [0, y_12], 'Color', [0.5 0 0.5]);
    plot(x_22, y_22, 'go', 'MarkerSize', m_2*10, 'MarkerFaceColor',  [0.5 0 0.5]);
    plot([x_12, x_22], [y_12, y_22], 'Color', [0.5 0 0.5]);



    axis equal;
   
    center_x = 0;
    center_y = 0; 
    
  
    Err=Err+(Y_test(1,i)+Y_test(3,i)-Y_pred(1,i)-Y_pred(3,i))^2;
    Errors(1,i)=Err;

    axis([center_x - 3, center_x + 3, center_y - 3, center_y + 3]); 
    hold off;
    drawnow; 
    pause(0.5); 
end
plot(Errors);

