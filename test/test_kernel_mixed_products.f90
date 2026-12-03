program test_kernel_mixed_products
 use sklearn,only:dp,pairwise_kernels
 use sklearn_common,only:require
 use sklearn_sparse,only:csr_matrix
 implicit none
 type(csr_matrix)::x
 real(dp),allocatable::y(:,:),k(:,:)
 x%n_rows=1;x%n_cols=1;x%indptr=[1,5];x%indices=[1,1,1,1]
 x%data=[1.e16_dp,1._dp,-1.e16_dp,.1_dp]
 y=reshape([1.1_dp,0._dp,2._dp],[3,1])
 k=pairwise_kernels(x,y)
 call require(all(abs(k(1,:)-[2.11_dp,0._dp,.2_dp])<1.e-14_dp),'CSR-dense stored-entry cancellation')
 k=pairwise_kernels(y,x)
 call require(all(abs(k(:,1)-[2.11_dp,0._dp,.2_dp])<1.e-14_dp),'dense-CSR stored-entry cancellation')
 x%n_rows=2000;x%n_cols=1000000
 x%indptr=[1,3,spread(3,1,1999)];x%indices=[1,1000000];x%data=[2._dp,3._dp]
 deallocate(y);allocate(y(2,x%n_cols));y=0;y(1,1000000)=4;y(2,1)=5
 k=pairwise_kernels(x,y)
 call require(all(shape(k)==[2000,2]).and.all(k(1,:)==[12._dp,10._dp]),'wide CSR-dense traversal')
 call require(all(k(2:,:)==0),'CSR-dense implicit zero rows')
 k=pairwise_kernels(y,x)
 call require(all(shape(k)==[2,2000]).and.all(k(:,1)==[12._dp,10._dp]),'wide dense-CSR traversal')
 call require(all(k(:,2:)==0),'dense-CSR implicit zero rows')
 call require(y(1,1000000)==4.and.y(2,1)==5.and.sum(y)==9,'dense query remains owned by caller')
 print *,'Stored-entry mixed CSR/dense kernel products: PASS'
end program
