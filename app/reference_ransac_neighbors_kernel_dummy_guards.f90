program reference_ransac_neighbors_kernel_dummy_guards
 use sklearn,only:dp,ransac_regressor,kneighbors_regressor,radius_neighbors_regressor,kernel_ridge,dummy_regressor,csr_from_dense,csc_from_csr,csc_matrix
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(ransac_regressor)::model
 type(kneighbors_regressor)::knn
 type(radius_neighbors_regressor)::radius
 type(kernel_ridge)::kernel_model
 type(dummy_regressor)::dummy
 type(csc_matrix)::query
 real(dp)::x(25,3),y(25),w(25)
 real(dp),allocatable::prediction(:,:)
 integer::kind,i,j
 character(32)::arg,mode
 call get_command_argument(1,arg);read(arg,*)kind;call get_command_argument(2,mode)
 do j=1,3
 do i=1,25;x(i,j)=sin(.31_dp*i*j);enddo
 enddo
 y=.7_dp*x(:,1)-.2_dp*x(:,3)+.5_dp;w=1
 select case(kind)
 case(0);allocate(model%base_estimator,source=knn)
 case(1);allocate(model%base_estimator,source=radius)
 case(2);allocate(model%base_estimator,source=kernel_model)
 case(3);allocate(model%base_estimator,source=dummy)
 end select
 if(mode/='missing_min')call model%set_min_samples(8)
 model%residual_threshold=10;model%max_trials=1
 select case(trim(mode))
 case('missing_min');call model%fit(x,y)
 case('weight_length');call model%fit(x,y,w(:2))
 case('query_width')
 call model%fit(x,y);prediction=model%predict_matrix(x(:,:2))
 if(kind==3)then
 write(*,'(*(es25.16e3,1x))')prediction
 stop
 endif
 case('query_nan_tail')
 call model%fit(csr_from_dense(x),y);query=csc_from_csr(csr_from_dense(x))
 query%data=[query%data,ieee_value(0._dp,ieee_quiet_nan)];query%indices=[query%indices,1]
 prediction=model%predict_matrix(query)
 write(*,'(*(es25.16e3,1x))')prediction
 stop
 end select
 print *,'unexpected neighbors/kernel/dummy RANSAC guard acceptance'
end program
