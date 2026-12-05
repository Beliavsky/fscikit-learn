program dense_classification_scores
 use sklearn,only:dp,select_k_best,univariate_classification_scores
 implicit none
 type(select_k_best)::model
 real(dp)::x(6,2)
 real(dp),allocatable::s(:),p(:),z(:,:)
 x(:,1)=[0._dp,1._dp,0._dp,9._dp,10._dp,9._dp];x(:,2)=[1._dp,2._dp,3._dp,1._dp,2._dp,3._dp]
 call univariate_classification_scores(x,[0,0,0,1,1,1],s,p)
 model=select_k_best(1);z=model%fit_transform(x,[0,0,0,1,1,1])
 print *,'Dense classification F scores:',s
 print *,'Selected dense columns:',size(z,2)
end program
