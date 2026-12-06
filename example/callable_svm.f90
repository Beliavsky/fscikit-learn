program callable_svm
 use sklearn,only:dp,svr
 implicit none
 type(svr)::model
 real(dp)::x(4,1),y(4)
 real(dp),allocatable::prediction(:)
 x(:,1)=[0._dp,1._dp,2._dp,3._dp];y=[0._dp,1._dp,4._dp,9._dp]
 model%kernel='callable';model%kernel_function=>quadratic
 call model%fit(x,y)
 prediction=model%predict(x)
 print *,'Callable SVR predictions:',prediction
contains
 function quadratic(a,b)result(gram)
  real(dp),intent(in)::a(:,:),b(:,:)
  real(dp),allocatable::gram(:,:)
  gram=(1._dp+matmul(a,transpose(b)))**2
 end function
end program
