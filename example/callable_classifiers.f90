program callable_classifiers
 use sklearn,only:dp,svc
 implicit none
 type(svc)::model
 real(dp)::x(8,2)
 real(dp),allocatable::probability(:,:)
 integer::y(8),i
 do i=1,8
  y(i)=mod(i,2);x(i,:)=[real(y(i),dp),real(i,dp)/10]
 end do
 model%kernel='callable';model%kernel_function=>quadratic;model%probability=.true.
 call model%fit(x,y);probability=model%predict_proba(x)
 print *,'Callable SVC probabilities:',probability(:,1)
contains
 function quadratic(a,b)result(gram)
  real(dp),intent(in)::a(:,:),b(:,:)
  real(dp),allocatable::gram(:,:)
  gram=(1._dp+matmul(a,transpose(b)))**2
 end function
end program
