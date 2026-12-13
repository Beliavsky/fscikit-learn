program test_ransac_neighbors_kernel_dummy
 use sklearn,only:dp,ransac_regressor,kneighbors_regressor,radius_neighbors_regressor,kernel_ridge,dummy_regressor,csr_from_dense
 use sklearn_common,only:require
 implicit none
 type(kneighbors_regressor)::knn
 type(radius_neighbors_regressor)::radius
 type(kernel_ridge)::kernel_model
 type(dummy_regressor)::dummy
 real(dp)::x(25,3),y(25,2)
 integer::i,j
 do j=1,3
 do i=1,25;x(i,j)=sin(.31_dp*i*j);enddo
 enddo
 y(:,1)=.7_dp*x(:,1)-.2_dp*x(:,3)+.5_dp;y(:,2)=.4_dp*x(:,2)+.3_dp*x(:,3)+.7_dp
 knn%n_neighbors=3;radius%radius=10;kernel_model%alpha=.05_dp
 call kernel_model%fit(x,y(:,:1));call require(kernel_model%matrix_target_,'KernelRidge lost its fitted column rank')
 call kernel_model%fit(x,y(:,1));call require(.not.kernel_model%matrix_target_,'KernelRidge retained a prior column rank')
 call exercise(knn);call exercise(radius);call exercise(kernel_model);call exercise(dummy)
 print *,'Direct RANSAC neighbors/kernel/dummy bases passed'
contains
 subroutine exercise(base)
 class(*),intent(inout)::base
 type(ransac_regressor)::model
 real(dp),allocatable::before(:,:),after(:,:),prediction(:,:)
 select type(base)
 type is(kneighbors_regressor);call base%fit(x,2*y);before=base%predict_matrix(x)
 type is(radius_neighbors_regressor);call base%fit(x,2*y);before=base%predict_matrix(x)
 type is(kernel_ridge);call base%fit(x,2*y);before=base%predict_multi(x)
 type is(dummy_regressor);call base%fit(x,2*y);before=base%predict_multi(x)
 end select
 allocate(model%base_estimator,source=base);call model%set_min_samples(8)
 model%max_trials=2;model%residual_threshold=10
 call model%fit(csr_from_dense(x),y);prediction=model%predict_matrix(csr_from_dense(x))
 select type(base)
 type is(kneighbors_regressor);after=base%predict_matrix(x)
 type is(radius_neighbors_regressor);after=base%predict_matrix(x)
 type is(kernel_ridge);after=base%predict_multi(x)
 type is(dummy_regressor);after=base%predict_multi(x)
 end select
 call require(all(before==after),'RANSAC changed its fitted nonparametric prototype')
 call require(count(model%inlier_mask_)==25.and.maxval(abs(prediction-before))>.1_dp,'invalid nonparametric RANSAC fit')
 end subroutine
end program
