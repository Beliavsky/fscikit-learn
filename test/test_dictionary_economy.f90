program test_dictionary_economy
 use sklearn_common,only:dp,require
 use sklearn_dictionary,only:dict_learning,dictionary_learning_result,sparse_pca
 implicit none
 type(dictionary_learning_result)::fit
 type(sparse_pca)::model
 real(dp)::x(6,4),q(3,2),expected(3,3)
 real(dp),allocatable::gram(:,:),z(:,:)
 integer::i,j
 do i=1,6
  x(i,:)=[1._dp,2._dp,-1._dp,3._dp]*i
 end do
 fit=dict_learning(x,6,.2_dp,max_iter=0,method='cd')
 call require(fit%n_iter==0.and.size(fit%errors)==0,'zero-iteration batch dictionary')
 gram=matmul(transpose(fit%code(:,:4)),fit%code(:,:4))
 do j=1,4
  gram(j,j)=gram(j,j)-1
 end do
 call require(maxval(abs(gram))<1.e-12_dp,'deficient dictionary initialization retains orthonormal left vectors')
 call require(all(fit%code(:,5:)==0).and.all(fit%dictionary(5:,:)==0),'overcomplete initial factors are zero padded')
 call require(maxval(abs(matmul(fit%code,fit%dictionary)-x))<1.e-12_dp,'initialized low-rank reconstruction')
 allocate(model%components_(3,2),model%mean_(2));model%mean_=0
 model%components_=reshape([1._dp,0._dp,1._dp,0._dp,1._dp,0._dp],[3,2])
 q=reshape([1._dp,2._dp,3._dp,4._dp,5._dp,6._dp],[3,2]);model%ridge_alpha=.2_dp
 z=model%transform(q);expected(:,1)=q(:,1)/2.2_dp;expected(:,2)=q(:,2)/1.2_dp;expected(:,3)=expected(:,1)
 call require(maxval(abs(z-expected))<1.e-12_dp,'SparsePCA uses dual Cholesky ridge for overcomplete components')
 model%ridge_alpha=0;z=model%transform(q)
 call require(maxval(abs(z(:,1)-q(:,1)/2))<1.e-12_dp.and.maxval(abs(z(:,2)-q(:,2)))<1.e-12_dp,'unpenalized dual projection')
 print *, 'Dictionary economy initialization, null vectors, padding and Ridge projection: PASS'
end program
