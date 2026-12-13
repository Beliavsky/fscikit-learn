program reference_model_selector_pipeline_driver
 use sklearn,only:dp,pipeline,select_from_model,ridge,lasso,logistic_regression,decision_tree_classifier,standard_scaler, &
 csr_matrix,csr_from_dense,csc_from_csr
 implicit none
 type(pipeline)::prototype,inner
 type(select_from_model)::selector
 type(ridge)::reg
 type(lasso)::sparse_reg
 type(logistic_regression)::logistic
 type(decision_tree_classifier)::tree
 type(standard_scaler)::scale
 class(*),allocatable::base
 type(csr_matrix)::stored,reduced
 real(dp),allocatable::x(:,:),y(:,:),w(:),weights(:),z(:,:),before(:,:),after(:,:)
 integer,allocatable::labels(:,:)
 integer::n,p,k,nested,storage,prefit,outputs,rank,weighted,config,i,input,output
 character(512)::arg,path
 logical::classifier
 call get_command_argument(1,arg);open(newunit=input,file=trim(arg),status='old')
 read(input,*)n,p,k,nested,storage,prefit,outputs,rank,weighted,config
 allocate(x(n,p),y(n,outputs),w(n));do i=1,n;read(input,*)x(i,:),y(i,:),w(i);enddo;close(input)
 labels=int(y);if(weighted==1)weights=w
 classifier=any(k==[2,4]);scale%with_mean=.false.
 reg%alpha=.7_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 sparse_reg%alpha=.03_dp;sparse_reg%tol=1.e-11_dp;sparse_reg%max_iter=10000
 logistic%solver='lbfgs';logistic%tol=1.e-10_dp;logistic%max_iter=10000
 tree%max_depth=4;tree%random_state=7
 select case(k)
 case(1);allocate(base,source=reg)
 case(2);allocate(base,source=tree)
 case(3);allocate(base,source=sparse_reg)
 case(4);allocate(base,source=logistic)
 end select
 allocate(inner%steps(2));inner%steps(1)%name='scale';allocate(inner%steps(1)%model,source=scale)
 inner%steps(2)%name='reg';allocate(inner%steps(2)%model,source=base)
 if(nested==1)then
  allocate(prototype%steps(2));prototype%steps(1)%name='scale';allocate(prototype%steps(1)%model,source=scale)
  prototype%steps(2)%name='inner';allocate(prototype%steps(2)%model,source=inner)
  path='named_steps.inner.named_steps.reg.'
 else
  prototype=inner;path='named_steps.reg.'
 endif
 if(k==2)then
  path=trim(path)//'feature_importances_'
 else
  path=trim(path)//'coef_'
 endif
 selector%importance_getter=path
 if(config==1)then
  selector%threshold='median';selector%max_features=2;selector%norm_order=-2
 endif
 stored=csr_from_dense(x)
 if(storage==0)then
  if(classifier)then
   if(rank==0)then
    call prototype%fit(x,labels(:,1),weights)
   else
    call prototype%fit(x,labels,weights)
   endif
  else
   if(rank==0)then
    call prototype%fit(x,y(:,1),weights)
   else
    call prototype%fit(x,y,weights)
   endif
  endif
 else
  if(classifier)then
   if(rank==0)then
    call prototype%fit(stored,labels(:,1),weights)
   else
    call prototype%fit(stored,labels,weights)
   endif
  else
   if(rank==0)then
    call prototype%fit(stored,y(:,1),weights)
   else
    call prototype%fit(stored,y,weights)
   endif
  endif
 endif
 if(classifier)then
  before=real(prototype%predict_class_matrix(x),dp)
 else
  before=prototype%predict_matrix(x)
 endif
 selector%prefit=prefit==1
 if(prefit==1)then
  if(storage==0)then
   call selector%fit(x(:1,:2),estimator=prototype)
  else if(storage==1)then
   call selector%fit(csr_from_dense(x(:1,:2)),estimator=prototype)
  else
   call selector%fit(csc_from_csr(csr_from_dense(x(:1,:2))),estimator=prototype)
  endif
 else
  if(storage==0)then
   if(rank==0)then
    call selector%fit(x,y(:,1),prototype,sample_weight=weights)
   else
    call selector%fit(x,y,prototype,sample_weight=weights)
   endif
  else if(storage==1)then
   if(rank==0)then
    call selector%fit(stored,y(:,1),prototype,sample_weight=weights)
   else
    call selector%fit(stored,y,prototype,sample_weight=weights)
   endif
  else
   if(rank==0)then
    call selector%fit(csc_from_csr(stored),y(:,1),prototype,sample_weight=weights)
   else
    call selector%fit(csc_from_csr(stored),y,prototype,sample_weight=weights)
   endif
  endif
 endif
 if(classifier)then
  after=real(prototype%predict_class_matrix(x),dp)
 else
  after=prototype%predict_matrix(x)
 endif
 call get_command_argument(2,arg);open(newunit=output,file=trim(arg),status='replace')
 call emit('before',reshape(before,[size(before)]));call emit('after',reshape(after,[size(after)]))
 call emit('importance',selector%feature_importances());call emit('threshold',[selector%threshold_value()])
 call emit('support',real(merge(1,0,selector%get_support()),dp));call emit('features',real([selector%n_features_in_],dp))
 z=selector%transform(x);call emit('dense',reshape(z,[size(z)]))
 reduced=selector%transform(stored);z=reduced%to_dense();call emit('sparse',reshape(z,[size(z)]))
 z=selector%inverse_transform(selector%transform(x));call emit('inverse',reshape(z,[size(z)]))
 close(output)
 contains
 subroutine emit(name,values)
 character(*),intent(in)::name
 real(dp),intent(in)::values(:)
 write(output,'(a,*(1x,es25.16e3))')name,values
 end subroutine
end program
