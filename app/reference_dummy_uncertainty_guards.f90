program reference_dummy_uncertainty_guards
 use sklearn,only:dp,dummy_regressor,csr_from_dense,pipeline,function_transformer,iterative_imputer, &
 ridge,bayesian_ridge,ard_regression,gaussian_process_regressor,csr_matrix
 implicit none
 type(dummy_regressor)::dummy
 type(pipeline)::chain
 type(function_transformer)::sparsify
 type(iterative_imputer)::imputer
 type(ridge)::r
 type(bayesian_ridge)::bayes
 type(ard_regression)::ard
 type(gaussian_process_regressor)::gp
 real(dp)::query(2,0),x(18,4)
 real(dp),allocatable::std(:),z(:,:)
 integer::i,j
 character(32)::mode
 call get_command_argument(1,mode)
 if(mode=='unfitted_dense')then
 std=dummy%predict_std(query);print *,'unexpected guard acceptance';stop
 endif
 if(mode=='unfitted_sparse')then
 std=dummy%predict_std(csr_from_dense(query));print *,'unexpected guard acceptance';stop
 endif
 do j=1,4
 do i=1,18
 x(i,j)=sin(.17_dp*i*j)+.03_dp*j
 enddo
 enddo
 do i=3,18,3;x(i,1)=-99;enddo
 sparsify%func_dense_to_csr=>to_csr
 allocate(chain%steps(2));chain%steps(1)%name='csr';allocate(chain%steps(1)%model,source=sparsify)
 chain%steps(2)%name='reg'
 select case(trim(mode))
 case('sparse_ridge');allocate(chain%steps(2)%model,source=r)
 case('sparse_bayes');allocate(chain%steps(2)%model,source=bayes)
 case('sparse_ard');allocate(chain%steps(2)%model,source=ard)
 case('sparse_gp');allocate(chain%steps(2)%model,source=gp)
 end select
 allocate(imputer%base_estimator,source=chain)
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=1;imputer%sample_posterior=.true.
 z=imputer%fit_transform(x);print *,'unexpected guard acceptance'
contains
 function to_csr(values)result(stored)
 real(dp),intent(in)::values(:,:)
 type(csr_matrix)::stored
 stored=csr_from_dense(values)
 end function
end program
