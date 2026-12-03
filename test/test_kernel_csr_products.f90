program test_kernel_csr_products
 use sklearn,only:dp,pairwise_kernels
 use sklearn_common,only:require
 use sklearn_sparse,only:csr_matrix
 implicit none
 type(csr_matrix)::x,y
 real(dp),allocatable::k(:,:)
 x%n_rows=1;x%n_cols=1;x%indptr=[1,5];x%indices=[1,1,1,1]
 x%data=[1.e16_dp,1._dp,-1.e16_dp,.1_dp]
 y=x;y%data=[1.e16_dp,2._dp,-1.e16_dp,.2_dp]
 k=pairwise_kernels(x,y)
 call require(k(1,1)==-1999999999999999.8_dp,'CSR multiplies stored duplicates before summation')
 k=pairwise_kernels(x,y,metric='cosine')
 call require(abs(k(1,1)+1.e-17_dp)<1.e-31_dp,'CSR cosine normalizes individual stored entries')
 ! A wide feature space must not trigger dense feature-row evaluation for each
 ! sample pair. There are only two stored entries in each of these matrices.
 x%n_rows=2000;x%n_cols=1000000
 x%indptr=[1,3,spread(3,1,1999)];x%indices=[1,1000000];x%data=[2._dp,3._dp]
 y%n_rows=3;y%n_cols=x%n_cols;y%indptr=[1,2,3,3];y%indices=[1000000,1];y%data=[4._dp,5._dp]
 k=pairwise_kernels(x,y)
 call require(all(shape(k)==[2000,3]).and.all(k(1,:)==[12._dp,10._dp,0._dp]),'wide sparse product')
 call require(all(k(2:,:)==0),'implicit sparse zero rows')
 print *,'Stored-entry CSR kernel products: PASS'
end program
