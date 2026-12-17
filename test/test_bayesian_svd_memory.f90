program test_bayesian_svd_memory
 use sklearn_common,only:dp,require
 use sklearn_bayesian_svd,only:bayesian_economy_svd
 implicit none
 integer,parameter::n=4,p=200000
 real(dp),allocatable::x(:,:),s(:),u(:,:),vt(:,:)
 integer::i
 allocate(x(n,p));x=0
 do i=1,n
  x(i,i)=1
 enddo
 call bayesian_economy_svd(x,s,u,vt)
 call require(all(shape(vt)==[n,p]).and.all(shape(u)==[n,n]),'wide Bayesian SVD has economy factors')
 call require(all(s==1).and.all(vt(:,n+1:)==0),'wide Bayesian SVD factors')
 print *,'Bayesian thin SVD memory: PASS'
end program
