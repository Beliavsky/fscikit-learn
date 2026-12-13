program test_ransac_coordinate
 use sklearn,only:dp,ransac_regressor,elastic_net,lasso,csr_from_dense,enet_path,lasso_path,coordinate_path_options,coordinate_path_result
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_common,only:require
 implicit none
 type(elastic_net)::enet
 type(lasso)::lasso_model
 type(legacy_random_state)::rng,expected
 type(coordinate_path_options)::options
 type(coordinate_path_result)::path
 real(dp)::x(36,3),y(36,2)
 integer::i,j,unused
 do j=1,3
 do i=1,36;x(i,j)=sin(.31_dp*i*j);enddo
 enddo
 y(:,1)=.7_dp*x(:,1)-.2_dp*x(:,3)+.5_dp;y(:,2)=.4_dp*x(:,2)+.3_dp*x(:,3)
 do i=1,2
 options%selection=merge('random','cyclic',i==1);call rng%seed(19);call expected%seed(19)
 path=enet_path(x,y(:,1),options,[.05_dp,.01_dp],rng_state=rng)
 unused=expected%integer_index(2147483647);unused=expected%integer_index(2147483647)
 call require(rng%raw_uint32()==expected%raw_uint32(),'coordinate path reset or consumed the wrong shared stream')
 path=lasso_path(csr_from_dense(x),y(:,1),options,[.05_dp],rng_state=rng)
 unused=expected%integer_index(2147483647)
 call require(rng%raw_uint32()==expected%raw_uint32(),'sparse Lasso path did not continue its shared stream')
 enet%selection=options%selection;lasso_model%selection=options%selection
 enet%alpha=.01_dp;lasso_model%alpha=.01_dp
 enet%warm_start=.true.;lasso_model%warm_start=.true.
 call exercise(enet);call exercise(lasso_model)
 enddo
 print *,'Shared coordinate-path RNG and direct RANSAC ElasticNet/Lasso passed'
contains
 subroutine exercise(base)
 class(elastic_net),intent(inout)::base
 type(ransac_regressor)::model
 real(dp),allocatable::before(:,:),after(:,:),prediction(:,:)
 call base%fit(x,2*y);before=base%predict_matrix(x)
 allocate(model%base_estimator,source=base);call model%set_min_samples(8)
 model%max_trials=2;model%residual_threshold=10
 call model%fit(csr_from_dense(x),y);prediction=model%predict_matrix(csr_from_dense(x))
 after=base%predict_matrix(x)
 call require(all(before==after),'RANSAC changed its coordinate prototype')
 call require(all(shape(prediction)==[36,2]).and.count(model%inlier_mask_)==36,'invalid coordinate RANSAC fit')
 call require(maxval(abs(prediction-before))>.1_dp,'RANSAC retained a prior coordinate fit')
 end subroutine
end program
