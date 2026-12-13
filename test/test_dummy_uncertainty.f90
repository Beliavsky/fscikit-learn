program test_dummy_uncertainty
 use sklearn,only:dp,dummy_regressor,csr_from_dense,pipeline,function_transformer,iterative_imputer
 use sklearn_common,only:require
 implicit none
 type(dummy_regressor)::base
 type(pipeline)::chain
 type(function_transformer)::sparsify
 type(iterative_imputer)::imputer
 real(dp)::x(12,3),y(12),query(7,0)
 real(dp),allocatable::std(:),matrix(:,:),filled(:,:)
 integer::i,j
 do j=1,3
 do i=1,12
 x(i,j)=sin(.3_dp*i*j)
 enddo
 enddo
 y=x(:,1);call base%fit(x,y)
 std=base%predict_std(csr_from_dense(query));matrix=base%predict_std_multi(query)
 call require(size(std)==7.and.all(std==0).and.all(matrix==0),'dummy uncertainty shape/zero values')
 sparsify%func_dense_to_csr=>to_csr
 allocate(chain%steps(2));chain%steps(1)%name='csr';allocate(chain%steps(1)%model,source=sparsify)
 chain%steps(2)%name='reg';allocate(chain%steps(2)%model,source=base)
 allocate(imputer%base_estimator,source=chain)
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%sample_posterior=.true.;imputer%max_iter=2
 x(3,1)=-99;filled=imputer%fit_transform(x)
 call require(filled(3,1)/=-99,'sparse-prefix posterior failed to impute')
 print *,'dummy uncertainty and sparse posterior smoke passed'
contains
 function to_csr(values)result(stored)
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  real(dp),intent(in)::values(:,:)
  type(csr_matrix)::stored
  stored=csr_from_dense(values)
 end function
end program
