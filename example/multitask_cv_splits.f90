program multitask_cv_splits
 use sklearn,only:dp,multi_task_elastic_net_cv
 implicit none
 type(multi_task_elastic_net_cv)::model
 real(dp)::x(8,2),y(8,2)
 integer::i
 do i=1,8
  x(i,:)=[real(i,dp),sin(real(i,dp))]
 end do
 y(:,1)=2*x(:,1)-x(:,2);y(:,2)=3*x(:,1)+x(:,2)
 allocate(model%splits(2))
 model%splits(1)%train=[1,2,3,4];model%splits(1)%test=[5,6]
 model%splits(2)%train=[1,2,3,4,5,6];model%splits(2)%test=[7,8]
 model%alphas=[.1_dp,.01_dp];model%l1_ratios=[.5_dp,1._dp]
 call model%fit(x,y)
 print *,'Multi-task custom CV alpha:',model%alpha_
 print *,'Multi-task custom CV coefficients:',model%coef_
end program
