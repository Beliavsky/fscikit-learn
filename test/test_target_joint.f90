program test_target_joint
 use sklearn,only:dp,transformed_target_regressor,standard_scaler,multi_task_elastic_net, &
  random_forest_regressor,kernel_ridge,gaussian_process_regressor,decision_tree_regressor,csr_matrix,csr_from_dense
 use sklearn_matrix_regression,only:fit_matrix_regressor,predict_matrix_regressor
 use sklearn_common,only:require
 implicit none
 type(transformed_target_regressor)::target,owned
 type(standard_scaler)::scale
 type(multi_task_elastic_net)::joint,manual
 type(random_forest_regressor)::forest,direct_forest
 type(kernel_ridge)::kernel
 type(gaussian_process_regressor)::gp
 type(decision_tree_regressor)::tree
 type(csr_matrix)::sparse
 real(dp)::x(24,3),y(24,2),weights(24)
 real(dp),allocatable::z(:,:),expected(:,:),prediction(:,:),saved(:,:)
 integer::i,n,p
 character(24)::mode
 ! Preserve this fixture's optimizer configuration.
 gp%optimizer='none'
 call get_command_argument(1,mode)
 if(trim(mode)=='memory')then
  n=25000;p=100000;allocate(joint%coef_(2,p),joint%intercept_(2));joint%coef_=0
  joint%coef_(1,:)=[(real(mod(i,7),dp),i=1,p)];joint%coef_(2,:)=-joint%coef_(1,:)
  joint%intercept_=[2._dp,-3._dp];joint%n_features_in_=p
  sparse%n_rows=n;sparse%n_cols=p;allocate(sparse%indptr(n+1),sparse%indices(n),sparse%data(n))
  sparse%indptr=[(i,i=1,n+1)];sparse%indices=[(1+mod(17*i,p),i=1,n)];sparse%data=.5_dp
  prediction=predict_matrix_regressor(joint,sparse)
  do i=1,n
   call require(prediction(i,1)==.5_dp*mod(sparse%indices(i),7)+2,'wide CSR joint output one')
   call require(prediction(i,2)==-.5_dp*mod(sparse%indices(i),7)-3,'wide CSR joint output two')
  end do
  print *,'wide joint CSR query passed',sum(prediction);stop
 end if
 do i=1,24
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
 end do
 y(:,1)=1+2*x(:,1)-x(:,2);y(:,2)=7-x(:,1)+3*x(:,3);weights=1;weights(1:2)=0
 joint%alpha=.03_dp;joint%tol=1.e-10_dp;joint%max_iter=2000;joint%warm_start=.true.
 allocate(target%regressor,source=joint);allocate(target%transformer,source=scale)
 select case(trim(mode))
 case('singleton')
  call target%fit(x,y(:,:1));error stop 'singleton multi-task target accepted'
 case('weights')
  call target%fit(x,y,weights);error stop 'weighted multi-task target accepted'
 case('sparse_fit')
  sparse=csr_from_dense(x);call target%fit(sparse,y);error stop 'sparse multi-task fit accepted'
 end select
 call joint%fit(x,2*y+1)
 deallocate(target%regressor);allocate(target%regressor,source=joint)
 call target%fit(x,y);call scale%fit(y);z=scale%transform(y)
 manual=joint;manual%warm_start=.false.;call manual%fit(x,z);expected=scale%inverse_transform(manual%predict(x))
 prediction=target%predict_matrix(x)
 call require(maxval(abs(prediction-expected))<1.e-12_dp,'joint group penalty and target inversion')
 select type(fitted=>target%regressor_)
 class is(multi_task_elastic_net)
  call require(all(shape(fitted%coef_)==[2,3]),'one jointly fitted multi-task model')
 class default;error stop 'multi-task targets were fitted independently'
 end select
 sparse=csr_from_dense(x);call require(maxval(abs(prediction-target%predict_matrix(sparse)))<1.e-12_dp,'joint CSR query')
 owned=target;saved=owned%predict_matrix(x);call target%fit(x,3*y-2)
 call require(all(saved==owned%predict_matrix(x)),'copied joint target wrapper owns fitted state')
 forest%n_estimators=5;forest%max_depth=3;forest%random_state=17;forest%warm_start=.true.
 call forest%fit(x,2*y+1,weights)
 target=transformed_target_regressor();allocate(target%regressor,source=forest);allocate(target%transformer,source=scale)
 call target%fit(x,y,weights)
 select type(fitted=>target%regressor_)
 class is(random_forest_regressor)
  call require(fitted%n_outputs_==2.and.size(fitted%estimators_)==5,'cold joint forest clone')
  call require(fitted%estimators_(1)%n_outputs_==2,'forest components share joint partitions')
 class default;error stop 'forest target wrapper did not retain its joint model'
 end select
 direct_forest=forest;direct_forest%warm_start=.false.;call direct_forest%fit(x,z,weights)
 expected=scale%inverse_transform(direct_forest%predict_multi(x))
 call require(maxval(abs(target%predict_matrix(x)-expected))<1.e-12_dp,'target forest discards prefitted warm trees')
 kernel%alpha_values=[.1_dp,.4_dp];kernel%kernel='linear'
 target=transformed_target_regressor();allocate(target%regressor,source=kernel);allocate(target%transformer,source=scale)
 call target%fit(x,y,weights)
 select type(fitted=>target%regressor_)
 type is(kernel_ridge);call require(size(fitted%dual_coef_multi_,2)==2,'joint kernel dual columns')
 class default;error stop 'kernel targets were fitted independently'
 end select
 gp%alpha=.1_dp;gp%normalize_y=.true.
 target=transformed_target_regressor();allocate(target%regressor,source=gp);allocate(target%transformer,source=scale)
 call target%fit(x,y);prediction=target%predict_matrix(x)
 call require(all(shape(prediction)==shape(y)),'joint GP target inversion')
 call target%fit(x,y(:,:1));prediction=target%predict_matrix(x)
 call require(all(shape(prediction)==[24,1]),'GP singleton refit preserves wrapper rank')
 tree%max_depth=3
 target=transformed_target_regressor();allocate(target%regressor,source=tree);allocate(target%transformer,source=scale)
 call target%fit(x,y,weights)
 select type(fitted=>target%regressor_)
 class is(decision_tree_regressor);call require(fitted%n_outputs_==2,'tree learns shared multi-output partitions')
 class default;error stop 'tree targets were fitted independently'
 end select
 print *,'joint transformed target tests passed'
end program
