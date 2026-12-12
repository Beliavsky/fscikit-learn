! sklearn 1.6.1 joint TransformedTargetRegressor comparison; original MIT harness.
program reference_target_joint_driver
 use sklearn,only:dp,transformed_target_regressor,standard_scaler,minmax_scaler,csr_matrix,csr_from_dense, &
  multi_task_elastic_net,multi_task_lasso,multi_task_elastic_net_cv,multi_task_lasso_cv, &
  decision_tree_regressor,extra_tree_regressor,random_forest_regressor,extra_trees_regressor, &
  gaussian_process_regressor,kernel_ridge,kneighbors_regressor,dummy_regressor
 use sklearn_matrix_regression,only:fit_matrix_regressor
 implicit none
 type(multi_task_elastic_net)::mt
 type(multi_task_lasso)::ml
 type(multi_task_elastic_net_cv)::mtcv
 type(multi_task_lasso_cv)::mlcv
 type(decision_tree_regressor)::tree
 type(extra_tree_regressor)::extra
 type(random_forest_regressor)::forest
 type(extra_trees_regressor)::extra_forest
 type(gaussian_process_regressor)::gp
 type(kernel_ridge)::kernel
 type(kneighbors_regressor)::neighbors
 type(dummy_regressor)::dummy
 type(transformed_target_regressor)::target,copied
 type(standard_scaler)::standard
 type(minmax_scaler)::minimum
 class(*),allocatable::base
 type(csr_matrix)::sparse
 real(dp),allocatable::x(:,:),y(:,:),q(:,:),weights(:),used_weights(:),prediction(:,:),transformed(:,:)
 integer::n,p,k,m,kind,weighted,transform,sparse_query,seed,ios,i
 ! Preserve this fixture's optimizer configuration.
 gp%optimizer='none'
 do
  read(*,*,iostat=ios)n,p,k,m,kind,weighted,transform,sparse_query,seed
  if(ios<0)exit
  if(ios/=0)error stop 'invalid joint target header'
  allocate(x(n,p),y(n,k),q(m,p),weights(n));read(*,*)x;read(*,*)y;read(*,*)q;read(*,*)weights
  if(allocated(used_weights))deallocate(used_weights)
  if(weighted==1)used_weights=weights
  mt=multi_task_elastic_net();mt%alpha=.03_dp;mt%tol=1.e-9_dp;mt%max_iter=2000;mt%warm_start=.true.
  ml=multi_task_lasso();ml%alpha=.03_dp;ml%tol=1.e-9_dp;ml%max_iter=2000;ml%warm_start=.true.
  mtcv=multi_task_elastic_net_cv();mtcv%alphas=[.1_dp,.01_dp];mtcv%l1_ratios=[.25_dp,.75_dp]
  mtcv%cv=3;mtcv%tol=1.e-9_dp;mtcv%max_iter=2000
  mlcv=multi_task_lasso_cv();mlcv%alphas=[.1_dp,.01_dp];mlcv%cv=3;mlcv%tol=1.e-9_dp;mlcv%max_iter=2000
  tree=decision_tree_regressor();tree%max_depth=3;tree%random_state=seed
  extra=extra_tree_regressor();extra%max_depth=3;extra%random_state=seed
  forest=random_forest_regressor();forest%n_estimators=5;forest%max_depth=3;forest%random_state=seed
  forest%warm_start=.true.
  extra_forest=extra_trees_regressor();extra_forest%n_estimators=5;extra_forest%max_depth=3
  extra_forest%random_state=seed;extra_forest%warm_start=.true.
  gp=gaussian_process_regressor(optimizer='none');gp%alpha=.1_dp;gp%length_scale=.7_dp;gp%normalize_y=.true.
  kernel=kernel_ridge();kernel%kernel='linear';kernel%alpha_values=[(.1_dp*i,i=1,k)]
  neighbors=kneighbors_regressor();neighbors%n_neighbors=3;neighbors%weights='distance'
  dummy=dummy_regressor()
  if(allocated(base))deallocate(base)
  select case(kind)
  case(0);allocate(base,source=mt)
  case(1);allocate(base,source=ml)
  case(2);allocate(base,source=mtcv)
  case(3);allocate(base,source=mlcv)
  case(4);allocate(base,source=tree)
  case(5);allocate(base,source=extra)
  case(6);allocate(base,source=forest)
  case(7);allocate(base,source=extra_forest)
  case(8);allocate(base,source=gp)
  case(9);allocate(base,source=kernel)
  case(10);allocate(base,source=neighbors)
  case(11);allocate(base,source=dummy)
  end select
  ! Prefit a different response so warm prototypes must be cloned cold.
  call fit_matrix_regressor(base,x,2*y+1)
  target=transformed_target_regressor();allocate(target%regressor,source=base)
  minimum=minmax_scaler();minimum%feature_min=-2;minimum%feature_max=3
  if(transform==0)then
   allocate(target%transformer,source=standard)
  else
   allocate(target%transformer,source=minimum)
  end if
  call target%fit(x,y,used_weights)
  sparse=csr_from_dense(q)
  if(sparse_query==1)then
   prediction=target%predict_matrix(sparse);transformed=target%transformed_predict(sparse)
  else
   prediction=target%predict_matrix(q);transformed=target%transformed_predict(q)
  end if
  call emit(reshape(prediction,[size(prediction)]));call emit(reshape(transformed,[size(transformed)]))
  call emit([target%score(x,y),target%score(x,y,weights)])
  copied=target;call target%fit(x,3*y-2,used_weights)
  if(sparse_query==1)then
   prediction=target%predict_matrix(sparse);transformed=copied%predict_matrix(sparse)
  else
   prediction=target%predict_matrix(q);transformed=copied%predict_matrix(q)
  end if
  call emit(reshape(prediction,[size(prediction)]));call emit(reshape(transformed,[size(transformed)]))
  call emit([real(target%n_outputs_,dp),real(target%n_transformed_outputs_,dp),real(target%n_features_in_,dp)])
  deallocate(x,y,q,weights)
 end do
contains
 subroutine emit(v)
  real(dp),intent(in)::v(:)
  write(*,'(*(es26.17e3,1x))')v
 end subroutine
end program
