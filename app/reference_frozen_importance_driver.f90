program reference_frozen_importance_driver
 use sklearn,only:dp,ridge,lasso,decision_tree_regressor,linear_svc,logistic_regression, &
 pipeline,standard_scaler,transformed_target_regressor,frozen_estimator,select_from_model, &
 csr_from_dense,csc_from_csr,csr_matrix
 use sklearn_common,only:require
 use sklearn_base_dispatch,only:regression,labels
 use sklearn_transformer_protocol,only:dense_transformer
 implicit none
 class(*),allocatable,target::prototype
 type(ridge)::reg
 type(lasso)::sparse_reg
 type(decision_tree_regressor)::tree
 type(linear_svc)::svm
 type(logistic_regression)::logistic
 type(pipeline)::chain
 type(transformed_target_regressor)::target_reg
 type(standard_scaler)::scaler
 type(frozen_estimator),target::inner
 type(frozen_estimator)::frozen
 type(select_from_model)::selector
 type(csr_matrix)::reduced
 real(dp),allocatable::x(:,:),y(:,:),weight(:),before(:,:),after(:,:),z(:,:)
 integer,allocatable::iy(:)
 integer::n,p,kind,outputs,prefit,depth,path_mode,storage,threshold_mode,i,j,u
 character(512)::arg,path
 call get_command_argument(1,arg);open(newunit=u,file=trim(arg),status='old')
 read(u,*)n,p,kind,outputs,prefit,depth,path_mode,storage,threshold_mode
 allocate(x(n,p),y(n,outputs),weight(n),iy(n))
 do i=1,n;read(u,*)x(i,:),y(i,:),weight(i);enddo;close(u)
 iy=nint(y(:,1))
 reg%alpha=.7_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 select case(kind)
 case(0)
  if(outputs==1)then
   call reg%fit(x,y(:,1),weight)
  else
   call reg%fit(x,y,weight)
  endif
  allocate(prototype,source=reg);path='coef_'
 case(1)
  sparse_reg%alpha=.04_dp;sparse_reg%tol=1.e-12_dp;sparse_reg%max_iter=10000
  call sparse_reg%fit(x,y(:,1),weight);allocate(prototype,source=sparse_reg);path='coef_'
 case(2)
  tree%max_depth=3;tree%random_state=7
  if(outputs==1)then
   call tree%fit(x,y(:,1),weight)
  else
   call tree%fit(x,y,weight)
  endif
  allocate(prototype,source=tree);path='feature_importances_'
 case(3)
  svm%dual='false';svm%penalty='l1';svm%tol=1.e-11_dp;svm%max_iter=10000
  call svm%fit(x,iy,weight);allocate(prototype,source=svm);path='coef_'
 case(4)
  scaler%with_mean=.false.;allocate(chain%steps(2))
  chain%steps(1)%name='scale';allocate(chain%steps(1)%model,source=scaler)
  chain%steps(2)%name='reg';allocate(chain%steps(2)%model,source=reg)
  if(outputs==1)then
   call chain%fit(x,y(:,1),weight)
  else
   call chain%fit(x,y,weight)
  endif
  allocate(prototype,source=chain);path='named_steps.reg.coef_'
 case(5)
  allocate(target_reg%regressor,source=reg);allocate(target_reg%transformer,source=scaler)
  if(outputs==1)then
   call target_reg%fit(x,y(:,1),weight)
  else
   call target_reg%fit(x,y,weight)
  endif
  allocate(prototype,source=target_reg);path='regressor_.coef_'
 case(6)
  logistic%solver='liblinear';logistic%penalty='l1';logistic%tol=1.e-11_dp;logistic%max_iter=10000
  call logistic%fit(x,iy,weight);allocate(prototype,source=logistic);path='coef_'
 end select
 call frozen%set_params(prototype)
 before=response()
 if(depth==2)then
  call inner%set_params(prototype);call frozen%set_params(inner)
 endif
 if(path_mode==0.and.kind/=4.and.kind/=5)path='auto'
 if(path_mode==1)path='estimator.'//trim(path)
 if(path_mode==2)path='estimator.estimator.'//trim(path)
 selector%importance_getter=path;selector%prefit=prefit==1;selector%max_features=3
 if(threshold_mode==1)selector%threshold='1.2*mean'
 selector%norm_order=-2
 if(prefit==1)then
  select case(storage)
  case(0);call selector%fit(x(:1,:3),estimator=frozen)
  case(1);call selector%fit(csr_from_dense(x(:1,:3)),estimator=frozen)
  case(2);call selector%fit(csc_from_csr(csr_from_dense(x(:1,:3))),estimator=frozen)
  end select
 else
  select case(storage)
  case(0);call selector%fit(x,-y(:,1),frozen,sample_weight=weight)
  case(1);call selector%fit(csr_from_dense(x),-y(:,1),frozen,sample_weight=weight)
  case(2);call selector%fit(csc_from_csr(csr_from_dense(x)),-y(:,1),frozen,sample_weight=weight)
  end select
 endif
 after=response();call require(all(before==after),'Frozen selector changed fitted predictions')
 write(*,'(*(i0,1x))')merge(1,0,selector%get_support())
 write(*,'(*(i0,1x))')selector%n_features_in_,selector%max_features_
 write(*,'(*(es25.16e3,1x))')selector%feature_importances(),selector%threshold_value()
 write(*,'(*(es25.16e3,1x))')frozen%bridge_importances(trim(path),2._dp,square=.true.)
 z=selector%transform(x);write(*,'(*(es25.16e3,1x))')z
 reduced=selector%transform(csr_from_dense(x));z=reduced%to_dense();write(*,'(*(es25.16e3,1x))')z
 z=selector%inverse_transform(z);write(*,'(*(es25.16e3,1x))')z
 write(*,'(*(es25.16e3,1x))')before,after
contains
 function response()result(values)
  real(dp),allocatable::values(:,:)
  select type(model=>prototype)
  type is(ridge);values=model%predict_matrix(x)
  type is(lasso);values=reshape(model%predict(x),[n,1])
  type is(decision_tree_regressor);values=model%predict_multi(x)
  type is(linear_svc);values=reshape(real(model%predict(x),dp),[n,1])
  type is(logistic_regression);values=reshape(real(model%predict(x),dp),[n,1])
  class is(dense_transformer);values=model%bridge_matrix(x)
  end select
 end function
end program
