program reference_gp_regression_composition_driver
 use sklearn_common,only:dp,require
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_base_dispatch,only:train_regressor,regression
 use sklearn_gp_kernels,only:constant_covariance,rbf_covariance,white_covariance,operator(*),operator(+)
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_sparse_leaf_dispatch,only:sparse_train_regressor
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_decomposition,only:pca
 use sklearn_frozen,only:frozen_estimator
 use sklearn_voting,only:voting_regressor,voting_estimator
 use sklearn_dummy,only:dummy_regressor
 use sklearn_bagging,only:bagging_regressor
 use sklearn_sequential_selection,only:sequential_feature_selector
 implicit none
 type(gaussian_process_regressor),target::base
 type(pipeline)::pipe
 type(standard_scaler)::scale
 type(pca)::components
 type(frozen_estimator)::frozen
 type(voting_regressor)::vote
 type(voting_estimator)::voters(2)
 type(dummy_regressor)::dummy
 type(bagging_regressor)::bag
 type(sequential_feature_selector)::sequence
 type(csr_matrix)::sx,sq
 real(dp),allocatable::x(:,:),y(:),w(:),q(:,:),prediction(:)
 integer,allocatable::mask(:),selected(:)
 integer::u,v,total,id,n,f,m,family,mode,weighted,storage,i
 character(512)::input,output
 ! Preserve this fixture's optimizer configuration.
 base%optimizer='none'
 call get_command_argument(1,input);call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');open(newunit=v,file=trim(output),status='replace')
 read(u,*)total
 do id=1,total
  read(u,*)n,f,m,family,mode,weighted,storage
  allocate(x(n,f),y(n),w(n),q(m,f),mask(f));read(u,*)x;read(u,*)y;read(u,*)w;read(u,*)q
  sx=csr_from_dense(x);sq=csr_from_dense(q);mask=1
  base=gaussian_process_regressor(optimizer='none')
  if(family==41)then
   base%normalize_y=.true.;base%alpha=.1_dp;base%length_scale=.7_dp;base%amplitude=1.4_dp
  else if(family==42)then
   base%alpha_values=.03_dp+.01_dp*mod([(i,i=1,n)],4)
   base%kernel=constant_covariance(1.2_dp,.true.)*rbf_covariance(.9_dp,.true.)+white_covariance(.05_dp,.true.)
  endif
  select case(mode)
  case(0)
   if(storage==1)then
    if(weighted==1)then
     call sparse_train_regressor(base,sx,y,w)
    else
     call sparse_train_regressor(base,sx,y)
    endif
   else
    if(weighted==1)then
     call train_regressor(base,x,y,w)
    else
     call train_regressor(base,x,y)
    endif
   endif
   prediction=regression(base,q)
  case(1,2)
   pipe=pipeline();allocate(pipe%steps(2));pipe%steps(1)%name='transform';pipe%steps(2)%name='gp'
   if(mode==1)then
    scale=standard_scaler();scale%with_mean=storage==0;allocate(pipe%steps(1)%model,source=scale)
   else
    components=pca();components%n_components=2;components%svd_solver='covariance_eigh'
    allocate(pipe%steps(1)%model,source=components)
   endif
   allocate(pipe%steps(2)%model,source=base)
   if(storage==0)then
    if(weighted==1)then
     call pipe%fit(x,y,w)
    else
     call pipe%fit(x,y)
    endif
    prediction=pipe%predict(q)
   else
    if(weighted==1)then
     call pipe%fit(sx,y,w)
    else
     call pipe%fit(sx,y)
    endif
    prediction=pipe%predict(sq)
   endif
  case(3)
   call base%fit(x,y);frozen%estimator=>base;call frozen%fit()
   call require(storage==0,'GPR sparse query is unsupported');prediction=frozen%predict(q)
  case(4)
   call require(storage==0,'GPR sparse fit is unsupported');vote=voting_regressor();vote%weights=[2._dp,1._dp]
   if(allocated(voters(1)%estimator))deallocate(voters(1)%estimator,voters(2)%estimator)
   voters(1)%name='gp';voters(2)%name='dummy';allocate(voters(1)%estimator,source=base);allocate(voters(2)%estimator,source=dummy)
   if(weighted==1)then
    call vote%fit(x,y,voters,w)
   else
    call vote%fit(x,y,voters)
   endif
   prediction=vote%predict(q)
  case(5)
   bag=bagging_regressor();bag%n_estimators=5;bag%max_samples_fraction=.8_dp;bag%max_features_fraction=.75_dp;bag%random_state=17;bag%bootstrap=.false.
   if(storage==0)then
    if(weighted==1)then
     call bag%fit(x,y,base,w)
    else
     call bag%fit(x,y,base)
    endif
    prediction=bag%predict(q)
   else
    if(weighted==1)then
     call bag%fit(sx,y,base,w)
    else
     call bag%fit(sx,y,base)
    endif
    prediction=bag%predict(sq)
   endif
  case(6)
   sequence=sequential_feature_selector();sequence%n_features_to_select=2;sequence%cv=3
   if(storage==0)then
    if(weighted==1)then
     call sequence%fit(x,y,base,sample_weight=w)
    else
     call sequence%fit(x,y,base)
    endif
   else
    if(weighted==1)then
     call sequence%fit(sx,y,base,sample_weight=w)
    else
     call sequence%fit(sx,y,base)
    endif
   endif
   mask=merge(1,0,sequence%get_support());selected=pack([(i,i=1,f)],mask==1)
   call base%fit(x(:,selected),y);prediction=base%predict(q(:,selected))
  end select
  write(v,*)id;write(v,*)prediction;write(v,*)mask
  deallocate(x,y,w,q,mask,prediction)
 enddo
 close(u);close(v)
end program
