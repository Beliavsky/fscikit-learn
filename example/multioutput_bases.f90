program multioutput_bases
 use sklearn,only:dp,multi_output_regressor,regressor_chain,elastic_net,svr
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(multi_output_regressor)::independent
 type(regressor_chain)::chain
 type(elastic_net)::coordinate
 type(svr)::kernel_model
 type(csr_matrix)::sparse
 real(dp)::x(12,2),y(12,2),weights(12)
 real(dp),allocatable::prediction(:,:)
 integer::i
 do i=1,12
  x(i,:)=[sin(real(i,dp)),cos(.3_dp*i)]
 end do
 y(:,1)=2*x(:,1)-x(:,2);y(:,2)=x(:,1)+.3_dp*x(:,2);weights=1;weights(1)=0
 sparse=csr_from_dense(x);coordinate%alpha=.03_dp;coordinate%l1_ratio=.4_dp
 call independent%fit(sparse,y,coordinate,weights);prediction=independent%predict(x)
 print '(a,i0)','Independent coordinate outputs:',size(prediction,2)
 kernel_model%gamma=.3_dp;chain%order=[2,1];chain%cv=3
 call chain%fit(sparse,y,kernel_model,weights);prediction=chain%predict(x)
 print '(a,i0)','Chained SVM outputs:',size(prediction,2)
end program
