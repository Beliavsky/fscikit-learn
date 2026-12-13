program test_model_selector_svm
 use sklearn,only:dp,select_from_model,linear_svc,linear_svr
 use sklearn_common,only:require
 implicit none
 type(select_from_model)::model
 type(linear_svc)::base
 real(dp)::x(12,3),y(12)
 real(dp),allocatable::z(:,:)
 integer::i
 do i=1,12
 x(i,:)=[real(i,dp),sin(real(i,dp)),cos(real(i,dp))];y(i)=merge(1._dp,0._dp,i>6)
 enddo
 base%dual='false';base%tol=1.e-9_dp
 z=model%fit_transform(x,y,base)
 call require(size(z,1)==12.and.size(z,2)>0,'SVM selector must select features')
 print *,'SVM selector smoke passed'
end program
