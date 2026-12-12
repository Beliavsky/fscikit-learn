program reference_iterative_estimators_driver
 use sklearn_common,only:dp
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_linear_model,only:ridge,linear_regression,elastic_net,bayesian_ridge,ard_regression
 use sklearn_neighbors,only:kneighbors_regressor
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_ensemble,only:extra_trees_regressor,random_forest_regressor
 use sklearn_dummy,only:dummy_regressor
 use sklearn_svm,only:svr
 use sklearn_sgd,only:sgd_regressor
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_gp_kernels,only:rbf_covariance
 use sklearn_imputer_estimators,only:fit_imputer_estimator,predict_imputer_estimator
 implicit none
 type(iterative_imputer)::model
 type(ridge)::r
 type(linear_regression)::ols
 type(elastic_net)::enet
 type(bayesian_ridge)::bayes
 type(ard_regression)::ard
 type(kneighbors_regressor)::knn
 type(decision_tree_regressor)::tree
 type(extra_trees_regressor)::extra
 type(random_forest_regressor)::forest
 type(dummy_regressor)::dummy
 type(svr)::support
 type(sgd_regressor)::sgd
 type(gaussian_process_regressor)::gp
 real(dp)::x(18,4),q(6,4),oldx(10,2),oldy(10)
 real(dp),allocatable::z(:,:),a(:,:),b(:,:),before(:),after(:)
 integer::kind,seed,variant,prefit,posterior,i,j,unit
 character(1024)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)kind,seed,variant,prefit,posterior;close(unit)
 r%alpha=.3_dp;r%solver='lsqr';r%tol=1.e-12_dp
 knn%n_neighbors=3
 tree%max_depth=3;tree%random_state=seed
 extra%n_estimators=7;extra%max_depth=3;extra%random_state=seed;extra%warm_start=.true.
 forest%n_estimators=7;forest%max_depth=3;forest%random_state=seed;forest%warm_start=.true.
 enet%alpha=.02_dp;enet%l1_ratio=.3_dp;enet%tol=1.e-10_dp;enet%max_iter=5000;enet%warm_start=.true.
 support%c=2;support%gamma=.5_dp;support%epsilon=.02_dp
 sgd%eta0=.01_dp;sgd%learning_rate='constant';sgd%max_iter=20;sgd%tol=-1;sgd%shuffle=.false.;sgd%random_state=seed;sgd%warm_start=.true.
 bayes%tol=1.e-6_dp;ard%tol=1.e-6_dp
 gp%kernel=rbf_covariance(1._dp);gp%optimizer='none';gp%alpha=1.e-3_dp
 select case(kind)
 case(1);allocate(model%base_estimator,source=r)
 case(2);allocate(model%base_estimator,source=knn)
 case(3);allocate(model%base_estimator,source=tree)
 case(4);allocate(model%base_estimator,source=extra)
 case(5);allocate(model%base_estimator,source=forest)
 case(6);allocate(model%base_estimator,source=dummy)
 case(7);allocate(model%base_estimator,source=ols)
 case(8);allocate(model%base_estimator,source=enet)
 case(9);allocate(model%base_estimator,source=support)
 case(10);allocate(model%base_estimator,source=sgd)
 case(11);allocate(model%base_estimator,source=bayes)
 case(12);allocate(model%base_estimator,source=ard)
 case(13);allocate(model%base_estimator,source=gp)
 end select
 do i=1,18
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
 end do
 q=x(:6,:)
 where(q/=-99)q=q+.13_dp
 oldx=x(:10,2:3);where(oldx==-99)oldx=0
 oldy=x(:10,2)
 if(prefit==1)then
  call fit_imputer_estimator(model%base_estimator,oldx,oldy)
  before=predict_imputer_estimator(model%base_estimator,oldx)
 end if
 model%missing_is_nan=.false.;model%missing_values=-99;model%max_iter=3;model%tol=0
 model%random_state=seed;model%sample_posterior=posterior==1
 if(variant==1)then
  model%n_nearest_features=2;model%imputation_order='random';model%add_indicator=.true.
 end if
 if(variant==2)model%max_iter=0
 z=model%fit_transform(x);a=model%transform(q);b=model%transform(q)
 write(*,'(*(es25.16e3,1x))')real(model%n_iter_,dp),real(model%n_features_with_missing_,dp),real(size(model%imputation_sequence_),dp)
 write(*,'(*(es25.16e3,1x))')z,a,b
 do i=1,size(model%imputation_sequence_)
  write(*,'(*(es25.16e3,1x))')real(model%imputation_sequence_(i)%feat_idx-1,dp),real(size(model%imputation_sequence_(i)%neighbor_feat_idx),dp),real(model%imputation_sequence_(i)%neighbor_feat_idx-1,dp)
 end do
 if(prefit==1)then
  after=predict_imputer_estimator(model%base_estimator,oldx)
  write(*,'(*(es25.16e3,1x))')before,after
 end if
end program
