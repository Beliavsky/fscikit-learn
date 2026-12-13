program reference_ransac_bases_driver
 use sklearn,only:dp,ransac_regressor,linear_regression,ridge,pipeline,standard_scaler, &
 transformed_target_regressor,decision_tree_regressor,tweedie_regressor,frozen_estimator, &
 csr_matrix,csr_from_dense,csc_from_csr
 use sklearn_transformer_protocol,only:dense_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_response_storage,only:matrix_prediction
 use sklearn_common,only:require
 implicit none
 type(ransac_regressor)::model,inner_robust
 type(linear_regression)::ols
 type(ridge),target::reg
 type(pipeline)::chain,inner
 type(transformed_target_regressor)::target_reg
 type(standard_scaler)::scale,yscale
 type(decision_tree_regressor)::tree
 type(tweedie_regressor)::glm
 type(frozen_estimator)::frozen
 class(*),allocatable::prototype
 type(composition_matrix)::design
 type(matrix_prediction)::response
 real(dp),allocatable::x(:,:),y(:,:),clean(:,:),w(:),weight(:),before(:,:),after(:,:),prediction(:,:)
 integer::n,p,kind,outputs,rank,storage,seed,weighted,profile,i,j,u
 real(dp)::score,weighted_score
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)n,p,kind,outputs,rank,storage,seed,weighted,profile
 allocate(x(n,p),y(n,outputs),clean(n,outputs),w(n))
 do i=1,n;read(u,*)x(i,:),y(i,:),clean(i,:),w(i);enddo;close(u)
 if(weighted==1)weight=w
 reg%alpha=.05_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 scale%with_mean=.false.;tree%max_depth=3;tree%random_state=7
 glm%alpha=.01_dp;glm%power=1.5_dp;glm%link='log';glm%tol=1.e-10_dp;glm%max_iter=400
 select case(kind)
 case(0);allocate(prototype,source=ols)
 case(1);allocate(prototype,source=reg)
 case(2,3,4,6,8)
 allocate(chain%steps(2));chain%steps(1)%name='scale';allocate(chain%steps(1)%model,source=scale)
 chain%steps(2)%name='reg'
 if(kind==8)then
 allocate(inner_robust%base_estimator,source=ols);call inner_robust%set_min_samples(4)
 inner_robust%max_trials=10;inner_robust%residual_threshold=.35_dp;inner_robust%random_state=7
 allocate(chain%steps(2)%model,source=inner_robust)
 else if(kind==4)then
 allocate(chain%steps(2)%model,source=tree)
 else if(kind==6)then
 allocate(chain%steps(2)%model,source=glm)
 else
 allocate(chain%steps(2)%model,source=reg)
 endif
 if(kind==3)then
 inner=chain;deallocate(chain%steps(2)%model);allocate(chain%steps(2)%model,source=inner)
 endif
 allocate(prototype,source=chain)
 case(5)
 allocate(target_reg%regressor,source=reg);allocate(target_reg%transformer,source=yscale)
 allocate(prototype,source=target_reg)
 case(7)
 if(rank==0)then
 call reg%fit(x(:14,:),clean(:14,1))
 else
 call reg%fit(x(:14,:),clean(:14,:))
 endif
 call frozen%set_params(reg);allocate(prototype,source=frozen)
 end select
 design%dense=x
 if(profile==1)then
 select type(prototype)
 class is(linear_regression)
 if(rank==0)then
 call prototype%fit(x(:14,:),clean(:14,1))
 else
 call prototype%fit(x(:14,:),clean(:14,:))
 endif
 class is(dense_transformer)
 block
 type(composition_matrix)::old
 old%dense=x(:14,:);call prototype%bridge_fit_regression(old,clean(:14,:),rank==0)
 end block
 end select
 before=prototype_prediction()
 model%is_data_valid=>valid_data;model%is_estimator_valid=>valid_model
 call model%set_min_samples(.3_dp)
 else
 call model%set_min_samples(8)
 endif
 allocate(model%base_estimator,source=prototype)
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
 call require(allocated(model%base_estimator_),'RANSAC lost configured fitted estimator')
 write(*,'(*(i0,1x))')merge(1,0,model%inlier_mask_)
 write(*,'(*(i0,1x))')model%n_trials_,model%n_skips_no_inliers_,model%n_skips_invalid_data_,model%n_skips_invalid_model_,model%min_samples_,model%n_features_in_,model%n_targets_
 write(*,'(*(es25.16e3,1x))')prediction,score,weighted_score
 if(profile==1)then
 after=prototype_prediction();call require(all(before==after),'RANSAC refitted its prototype')
 write(*,'(*(es25.16e3,1x))')before,after
 endif
contains
 function prototype_prediction()result(values)
 real(dp),allocatable::values(:,:)
 select type(prototype)
 class is(linear_regression);values=prototype%predict_matrix(x)
 class is(dense_transformer)
 response=prototype%bridge_response_readonly(design,'predict');values=response%values
 end select
 end function
 logical function valid_data(values,target)result(ok)
 real(dp),intent(in)::values(:,:),target(:,:)
 ok=sum(values(:,1))/size(values,1)<.4_dp
 end function
 logical function valid_model(candidate,values,target)result(ok)
 class(*),intent(in)::candidate
 real(dp),intent(in)::values(:,:),target(:,:)
 ok=.false.
 select type(candidate)
 class is(linear_regression);ok=allocated(candidate%coef_).or.allocated(candidate%coef_matrix_)
 class is(dense_transformer);ok=candidate%is_fitted()
 end select
 ok=ok.and.sum(values(:,2))/size(values,1)<.15_dp
 end function
end program
