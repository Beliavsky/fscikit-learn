program svm_iteration_controls
 use sklearn,only:dp,svc,csr_from_dense
 implicit none
 type(svc)::model
 real(dp)::x(8,2)
 integer::y(8),i
 do i=1,8
  y(i)=merge(-7,11,i<=4)
  x(i,:)=[real(i,dp)/8,real(mod(i,2),dp)/10]
 end do
 model%gamma=1
 call model%fit(csr_from_dense(x),y)
 print *,'Unlimited SVC iterations:',model%n_iter_
 model%max_iter=0;call model%fit(x,y)
 print *,'Initialization-only SVC:',model%n_iter_,model%fit_status_
end program
