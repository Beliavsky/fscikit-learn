program test_pca_product
 use sklearn_common,only:dp,require
 use sklearn_pca_product,only:pca_project,pca_product,pca_source_mean
 implicit none
 real(dp)::x(3,5),c(2,5),zero(0,5)
 real(dp),allocatable::v(:,:),w(:,:),mean(:)
 integer::i,j
 do j=1,5
  do i=1,3
   x(i,j)=real(i*j,dp)
  end do
  c(:,j)=[real(j,dp),-real(j,dp)]
 end do
 v=pca_project(x,c);w=matmul(x,transpose(c))
 call require(all(v==w),'integer-exact projection')
 v=pca_project(zero,c)
 call require(all(shape(v)==[0,2]),'empty projection batch')
 v=pca_product(reshape([1._dp,2._dp],[1,2]),c)
 call require(all(v(1,:)==-c(1,:)),'row inverse product')
 mean=pca_source_mean(reshape([1.e16_dp,1._dp,1._dp,-1.e16_dp,1._dp,1._dp,1._dp,1._dp],[8,1]))
 call require(mean(1)==.5_dp,'NumPy contiguous single-feature mean lanes')
 print *, 'PCA forward/inverse reductions and contiguous mean: PASS'
end program
