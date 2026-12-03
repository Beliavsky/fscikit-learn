program test_dense_kernel_rounding
 use sklearn,only:dp,pairwise_kernels
 use sklearn_common,only:require
 implicit none
 real(dp),allocatable::x(:,:),y(:,:),k(:,:),cosine(:,:)
 integer::i,j
 x=reshape([16905.25703800356_dp,-4659.373705408328_dp,328.201636785844_dp],[1,3])
 y=x
 k=pairwise_kernels(x,y,metric='rbf',gamma=.4_dp)
 call require(abs(k(1,1)-.9999999523162854_dp)<1.e-15_dp,'copied dense RBF retains Source Gram cancellation')
 k=pairwise_kernels(x,metric='rbf',gamma=.4_dp)
 call require(k(1,1)==1,'same-storage RBF applies Source self-diagonal shortcut')
 deallocate(x,y);allocate(x(193,17))
 do j=1,17
  do i=1,193
   x(i,j)=real(mod(i+j,7)-3,dp)
  end do
 end do
 k=pairwise_kernels(x,metric='linear')
 call require(all(k==transpose(k)),'blocked dense self products are symmetric')
 call require(k(1,1)==sum(x(1,:)**2),'self product diagonal')
 cosine=pairwise_kernels(x,metric='cosine')
 call require(all(cosine==transpose(cosine)),'normalized self products are symmetric')
 call require(abs(cosine(1,1)-1._dp)<1.e-15_dp,'normalized self product diagonal')
 print *,'Dense kernel norms, blocked self products and cancellation: PASS'
end program
