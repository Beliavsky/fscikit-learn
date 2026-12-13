program reference_ransac_nonfinite_driver
 use sklearn,only:dp,ransac_regressor,pipeline,standard_scaler,function_transformer, &
 decision_tree_regressor,ridge,dummy_regressor,csr_matrix,csr_from_dense,csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 type(ransac_regressor)::model
 type(pipeline)::base
 type(standard_scaler)::scale
 type(function_transformer)::function
 type(decision_tree_regressor)::tree
 type(ridge)::reg
 type(dummy_regressor)::dummy
 real(dp),allocatable::x(:,:),query(:,:),y(:,:),w(:),weight(:),prediction(:,:),vector(:)
 real(dp)::score,weighted_score
 integer::n,p,kind,outputs,storage,seed,weighted,callback,i,u
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)n,p,kind,outputs,storage,seed,weighted,callback
 allocate(x(n,p),query(n,p),y(n,outputs),w(n))
 do i=1,n;read(u,*)x(i,:),query(i,:),y(i,:),w(i);enddo;close(u)
 if(weighted==1)weight=w
 reg%alpha=.05_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 tree%max_depth=3;tree%random_state=7;scale%with_mean=.false.
 if(kind/=4)then
 allocate(base%steps(2));base%steps(1)%name='feature';base%steps(2)%name='reg'
 select case(kind)
 case(0,3)
 allocate(base%steps(1)%model,source=scale)
 if(kind==0)then
 allocate(base%steps(2)%model,source=tree)
 else
 allocate(base%steps(2)%model,source=reg)
 endif
 case(1)
 function%func=>repair_dense;function%func_csr=>repair_sparse;function%accept_sparse=.true.
 allocate(base%steps(1)%model,source=function);allocate(base%steps(2)%model,source=reg)
 case(2)
 function%accept_sparse=.true.
 allocate(base%steps(1)%model,source=function);allocate(base%steps(2)%model,source=dummy)
 end select
 allocate(model%base_estimator,source=base)
 endif
 call model%set_min_samples(8);model%residual_threshold=.35_dp;model%max_trials=80;model%random_state=seed
 if(callback==1)model%is_data_valid=>finite_subset
 select case(storage)
 case(0)
 if(outputs==1)then
 if(allocated(weight))then
 call model%fit(x,y(:,1),weight)
 else
 call model%fit(x,y(:,1))
 endif
 else
 call model%fit(x,y,weight)
 endif
 case(1)
 if(outputs==1)then
 call model%fit(csr_from_dense(x),y(:,1),weight)
 else
 call model%fit(csr_from_dense(x),y,weight)
 endif
 case(2)
 if(outputs==1)then
 call model%fit(csc_from_csr(csr_from_dense(x)),y(:,1),weight)
 else
 call model%fit(csc_from_csr(csr_from_dense(x)),y,weight)
 endif
 end select
 write(*,'(*(i0,1x))')merge(1,0,model%inlier_mask_)
 write(*,'(*(i0,1x))')model%n_trials_,model%n_skips_no_inliers_,model%n_skips_invalid_data_,model%n_skips_invalid_model_,model%min_samples_,model%n_features_in_,model%n_targets_
 flush(6)
 select case(storage)
 case(0)
 prediction=model%predict_matrix(query)
 if(outputs==1)then
 vector=model%predict(query);score=model%score(query,y(:,1));weighted_score=model%score(query,y(:,1),w)
 else
 score=model%score(query,y);weighted_score=model%score(query,y,w)
 endif
 case(1)
 prediction=model%predict_matrix(csr_from_dense(query))
 if(outputs==1)then
 vector=model%predict(csr_from_dense(query));score=model%score(csr_from_dense(query),y(:,1));weighted_score=model%score(csr_from_dense(query),y(:,1),w)
 else
 score=model%score(csr_from_dense(query),y);weighted_score=model%score(csr_from_dense(query),y,w)
 endif
 case(2)
 prediction=model%predict_matrix(csc_from_csr(csr_from_dense(query)))
 if(outputs==1)then
 vector=model%predict(csc_from_csr(csr_from_dense(query)));score=model%score(csc_from_csr(csr_from_dense(query)),y(:,1));weighted_score=model%score(csc_from_csr(csr_from_dense(query)),y(:,1),w)
 else
 score=model%score(csc_from_csr(csr_from_dense(query)),y);weighted_score=model%score(csc_from_csr(csr_from_dense(query)),y,w)
 endif
 end select
 write(*,'(*(es25.16e3,1x))')prediction,score,weighted_score
 if(outputs==1)write(*,'(*(es25.16e3,1x))')vector
contains
 function repair_dense(values)result(repaired)
 real(dp),intent(in)::values(:,:)
 real(dp),allocatable::repaired(:,:)
 repaired=values;where(.not.ieee_is_finite(repaired))repaired=0
 end function
 function repair_sparse(values)result(repaired)
 type(csr_matrix),intent(in)::values
 type(csr_matrix)::repaired
 repaired=values;where(.not.ieee_is_finite(repaired%data))repaired%data=0
 end function
 logical function finite_subset(values,target)result(ok)
 real(dp),intent(in)::values(:,:),target(:,:)
 ok=all(ieee_is_finite(values))
 end function
end program
