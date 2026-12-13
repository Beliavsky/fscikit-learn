program reference_ransac_forests_driver
 use sklearn,only:dp,ransac_regressor,random_forest_regressor,extra_trees_regressor,csr_from_dense,csc_from_csr
 use sklearn_common,only:require
 implicit none
 type(ransac_regressor)::model
 class(*),allocatable::prototype
 real(dp),allocatable::data_trace(:),x(:,:),y(:,:),clean(:,:),w(:),weight(:),prediction(:,:),before(:,:),after(:,:),vector(:)
 real(dp)::score,weighted_score
 integer::n,p,kind,rank,outputs,storage,seed,weighted,profile,i,u,trace_unit
 logical::prefit
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)n,p,kind,rank,outputs,storage,seed,weighted,profile
 allocate(x(n,p),y(n,outputs),clean(n,outputs),w(n))
 do i=1,n;read(u,*)x(i,:),y(i,:),clean(i,:),w(i);enddo;close(u)
 if(kind==0)then
 allocate(prototype,source=random_forest_regressor())
 else
 allocate(prototype,source=extra_trees_regressor())
 endif
 select type(tree=>prototype)
 class is(random_forest_regressor)
 tree%n_estimators=3;tree%max_depth=3;tree%random_state=73
 select case(profile)
 case(1)
 tree%n_estimators=4;tree%criterion='absolute_error';tree%min_samples_leaf=2
 tree%max_leaf_nodes=7;tree%min_impurity_decrease=.0001_dp;tree%ccp_alpha=.002_dp
 call tree%set_max_features(.67_dp);call tree%set_bootstrap(.true.);call tree%set_max_samples(.7_dp)
 tree%oob_score=.true.
 case(2)
 tree%n_estimators=4;tree%criterion='poisson';tree%max_depth=4;tree%min_weight_fraction_leaf=.03_dp;tree%ccp_alpha=.001_dp
 call tree%set_min_samples_leaf(.12_dp);call tree%set_min_samples_split(.3_dp);call tree%set_max_features('sqrt')
 call tree%set_bootstrap(.false.);tree%warm_start=.true.
 case(3)
 tree%n_estimators=5;tree%criterion='friedman_mse';tree%max_depth=4;tree%max_leaf_nodes=9;tree%monotonic_cst=[1,0,0]
 call tree%set_bootstrap(.true.);call tree%set_max_samples(.8_dp);tree%oob_score=.true.;tree%warm_start=.true.
 end select
 end select
 prefit=profile/=0.and..not.(profile==3.and.outputs>1)
 if(prefit)then
 select type(tree=>prototype)
 class is(random_forest_regressor);call tree%fit(x(:14,:),1.3_dp*clean(:14,:));before=tree%predict_multi(x)
 end select
 endif
 if(profile/=0)then
 model%is_estimator_valid=>valid_model;call model%set_min_samples(.3_dp)
 else
 call model%set_min_samples(8)
 endif
 allocate(data_trace(0));model%is_data_valid=>valid_data
 allocate(model%base_estimator,source=prototype)
 if(weighted>0)weight=w
 model%residual_threshold=.35_dp;model%max_trials=60;model%random_state=seed
 select case(storage)
 case(0)
 if(rank==0)then
 if(allocated(weight))then
 call model%fit(x,y(:,1),weight)
 else
 call model%fit(x,y(:,1))
 endif
 else
 call model%fit(x,y,weight)
 endif
 prediction=model%predict_matrix(x)
 if(rank==0)then
 score=model%score(x,y(:,1));weighted_score=model%score(x,y(:,1),w)
 else
 score=model%score(x,y);weighted_score=model%score(x,y,w)
 endif
 case(1)
 if(rank==0)then
 call model%fit(csr_from_dense(x),y(:,1),weight)
 else
 call model%fit(csr_from_dense(x),y,weight)
 endif
 prediction=model%predict_matrix(csr_from_dense(x))
 if(rank==0)then
 score=model%score(csr_from_dense(x),y(:,1));weighted_score=model%score(csr_from_dense(x),y(:,1),w)
 else
 score=model%score(csr_from_dense(x),y);weighted_score=model%score(csr_from_dense(x),y,w)
 endif
 case(2)
 if(rank==0)then
 call model%fit(csc_from_csr(csr_from_dense(x)),y(:,1),weight)
 else
 call model%fit(csc_from_csr(csr_from_dense(x)),y,weight)
 endif
 prediction=model%predict_matrix(csc_from_csr(csr_from_dense(x)))
 if(rank==0)then
 score=model%score(csc_from_csr(csr_from_dense(x)),y(:,1));weighted_score=model%score(csc_from_csr(csr_from_dense(x)),y(:,1),w)
 else
 score=model%score(csc_from_csr(csr_from_dense(x)),y);weighted_score=model%score(csc_from_csr(csr_from_dense(x)),y,w)
 endif
 end select
 if(outputs==1)then
 select case(storage)
 case(0);vector=model%predict(x)
 case(1);vector=model%predict(csr_from_dense(x))
 case(2);vector=model%predict(csc_from_csr(csr_from_dense(x)))
 end select
 endif
 write(*,'(*(i0,1x))')merge(1,0,model%inlier_mask_)
 write(*,'(*(i0,1x))')model%n_trials_,model%n_skips_no_inliers_,model%n_skips_invalid_data_,model%n_skips_invalid_model_,model%min_samples_,model%n_features_in_,model%n_targets_
 write(*,'(*(es25.16e3,1x))')prediction,score,weighted_score
 if(prefit)then
 select type(saved=>model%base_estimator)
 class is(random_forest_regressor);after=saved%predict_multi(x)
 end select
 call require(all(before==after),'RANSAC changed its fitted tree prototype')
 write(*,'(*(es25.16e3,1x))')before,after
 endif
 if(outputs==1)write(*,'(*(es25.16e3,1x))')vector
 select type(forest=>model%base_estimator_)
 class is(random_forest_regressor)
 write(*,'(*(I0,1X))')size(forest%estimators_),(forest%estimators_(i)%random_state,i=1,size(forest%estimators_))
 write(*,'(*(ES25.16E3,1X))')forest%feature_importances_
 if(allocated(forest%oob_prediction_multi_))then
 write(*,'(*(I0,1X))')shape(forest%oob_prediction_multi_)
 write(*,'(*(ES25.16E3,1X))')forest%oob_score_,forest%oob_prediction_multi_
 else if(allocated(forest%oob_prediction_))then
 write(*,'(*(I0,1X))')size(forest%oob_prediction_),1
 write(*,'(*(ES25.16E3,1X))')forest%oob_score_,forest%oob_prediction_
 else
 write(*,'(A)')'0 0 0'
 endif
 end select
contains
 logical function valid_data(values,target)result(ok)
 real(dp),intent(in)::values(:,:),target(:,:)
 data_trace=[data_trace,values(:,1)]
 open(newunit=trace_unit,file=trim(path)//'.trace',status='replace')
 write(trace_unit,'(*(es25.16e3,1x))')data_trace;close(trace_unit)
 ok=.true.;if(profile/=0)ok=sum(values(:,1))/size(values,1)<.4_dp
 end function
 logical function valid_model(candidate,values,target)result(ok)
 class(*),intent(in)::candidate
 real(dp),intent(in)::values(:,:),target(:,:)
 ok=.false.
 select type(candidate)
 class is(random_forest_regressor);ok=allocated(candidate%estimators_)
 end select
 ok=ok.and.sum(values(:,2))/size(values,1)<.15_dp
 end function
end program
