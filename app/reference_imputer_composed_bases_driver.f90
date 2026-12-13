program reference_imputer_composed_bases_driver
 use sklearn,only:dp,iterative_imputer,pipeline,standard_scaler,ridge,bayesian_ridge,ard_regression, &
 gaussian_process_regressor,transformed_target_regressor,frozen_estimator
 use sklearn_gp_kernels,only:rbf_covariance
 use sklearn_imputer_estimators,only:fit_imputer_estimator,predict_imputer_estimator,regressor_predict_distribution
 use sklearn_feature_storage,only:composition_matrix
 implicit none
 type(iterative_imputer)::model,prefix
 type(pipeline)::base,inner
 type(transformed_target_regressor)::target_reg
 type(frozen_estimator)::frozen
 type(standard_scaler)::scale
 type(ridge)::r
 type(bayesian_ridge)::bayes
 type(ard_regression)::ard
 type(gaussian_process_regressor)::gp
 class(*),allocatable,target::frozen_target
 class(*),allocatable::prototype
 type(composition_matrix)::design
 real(dp)::x(18,4),q(6,4)
 real(dp),allocatable::oldx(:,:),oldy(:),z(:,:),a(:,:),b(:,:),before(:),after(:),mean(:),std(:),follow(:)
 integer::kind,seed,variant,prefit,posterior,i,j,u,neighbors
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)kind,seed,variant,prefit,posterior;close(u)
 do j=1,4
 do i=1,18
 x(i,j)=sin(.17_dp*i*j)+.03_dp*j
 enddo
 enddo
 oldy=x(:10,2)
 do i=1,18
 if(mod(i,3)==0)x(i,1)=-99
 if(mod(i,4)==0)x(i,3)=-99
 enddo
 q=x(:6,:);where(q/=-99)q=q+.13_dp
 neighbors=3;if(variant==1)neighbors=2
 oldx=x(:10,2:1+neighbors);where(oldx==-99)oldx=0
 if(kind==9)then
 oldx(3,1)=-99;oldx(6,2)=-99
 endif
 r%alpha=.3_dp;r%solver='lsqr';r%tol=1.e-12_dp
 bayes%tol=1.e-6_dp;ard%tol=1.e-6_dp
 gp%kernel=rbf_covariance(1._dp);gp%optimizer='none';gp%alpha=1.e-3_dp
 allocate(base%steps(2));base%steps(1)%name='scale';allocate(base%steps(1)%model,source=scale)
 base%steps(2)%name='reg'
 select case(kind)
 case(0);allocate(base%steps(2)%model,source=r)
 case(1,4,9,10);allocate(base%steps(2)%model,source=bayes)
 case(2);allocate(base%steps(2)%model,source=ard)
 case(3);allocate(base%steps(2)%model,source=gp)
 case(5,11)
 allocate(target_reg%regressor,source=r);allocate(target_reg%transformer,source=scale)
 if(kind==11)allocate(base%steps(2)%model,source=target_reg)
 case(6,7,8)
 if(kind==6)then
 allocate(frozen_target,source=r)
 else
 allocate(frozen_target,source=bayes)
 endif
 call fit_imputer_estimator(frozen_target,oldx,oldy);call frozen%set_params(frozen_target)
 if(kind==8)allocate(base%steps(2)%model,source=frozen)
 end select
 if(kind==4)then
 inner=base;deallocate(base%steps(2)%model);allocate(base%steps(2)%model,source=inner)
 endif
 if(kind==9)then
 prefix%missing_is_nan=.false.;prefix%missing_values=-99;prefix%max_iter=2;prefix%tol=0
 prefix%sample_posterior=.true.;prefix%random_state=seed
 deallocate(base%steps(1)%model);allocate(base%steps(1)%model,source=prefix)
 endif
 if(kind==10)then
 call base%fit(oldx,oldy);allocate(frozen_target,source=base);call frozen%set_params(frozen_target)
 endif
 select case(kind)
 case(5);allocate(prototype,source=target_reg)
 case(6,7,10);allocate(prototype,source=frozen)
 case default;allocate(prototype,source=base)
 end select
 if(prefit==1)then
 call fit_imputer_estimator(prototype,oldx,oldy);before=predict_imputer_estimator(prototype,oldx)
 if(kind==9)then
 design%dense=oldx;call regressor_predict_distribution(prototype,design,mean,std)
 follow=predict_imputer_estimator(prototype,oldx)
 endif
 endif
 allocate(model%base_estimator,source=prototype)
 model%missing_is_nan=.false.;model%missing_values=-99;model%max_iter=3;model%tol=0
 model%random_state=seed;model%sample_posterior=posterior==1
 if(variant==1)then
 model%n_nearest_features=2;model%imputation_order='random';model%add_indicator=.true.
 endif
 z=model%fit_transform(x);a=model%transform(q);b=model%transform(q)
 write(*,'(*(i0,1x))')model%n_iter_,model%n_features_with_missing_,size(model%imputation_sequence_)
 write(*,'(*(es25.16e3,1x))')z,a,b
 do i=1,size(model%imputation_sequence_)
 write(*,'(*(i0,1x))')model%imputation_sequence_(i)%feat_idx-1,size(model%imputation_sequence_(i)%neighbor_feat_idx),model%imputation_sequence_(i)%neighbor_feat_idx-1
 enddo
 if(prefit==1)then
 after=predict_imputer_estimator(prototype,oldx)
 write(*,'(*(es25.16e3,1x))')before,after
 if(kind==9)write(*,'(*(es25.16e3,1x))')mean,std,follow
 endif
end program
