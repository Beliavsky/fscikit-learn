program reference_recursive_pipeline_driver
 use sklearn,only:dp,pipeline,rfe,rfecv,ridge,logistic_regression,decision_tree_classifier,tweedie_regressor,standard_scaler, &
 csr_matrix,csr_from_dense,csc_from_csr,kfold
 implicit none
 type(pipeline)::prototype,inner
 type(ridge)::reg
 type(logistic_regression)::logistic
 type(decision_tree_classifier)::tree
 type(tweedie_regressor)::tweedie
 type(standard_scaler)::scale
 type(kfold)::splitter
 type(csr_matrix)::stored,reduced
 class(*),allocatable::base
 class(rfe),allocatable::model
 real(dp),allocatable::x(:,:),y(:,:),w(:),fit_weight(:),cv_weight(:),score_weight(:),z(:,:),before(:,:),after(:,:)
 integer,allocatable::labels(:,:)
 integer::n,p,k,nested,storage,cv,outputs,rank,wm,config,scorer,i,input,output
 real(dp)::score
 character(512)::arg,path
 character(64)::name
 logical::classifier
 call get_command_argument(1,arg);open(newunit=input,file=trim(arg),status='old')
 read(input,*)n,p,k,nested,storage,cv,outputs,rank,wm,config,scorer
 allocate(x(n,p),y(n,outputs),w(n));do i=1,n;read(input,*)x(i,:),y(i,:),w(i);enddo;close(input)
 labels=int(y);classifier=any(k==[2,3]);scale%with_mean=.false.
 reg%alpha=.7_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 logistic%solver='lbfgs';logistic%tol=1.e-10_dp;logistic%max_iter=10000
 tree%max_depth=4;tree%random_state=7
 tweedie%power=1.5_dp;tweedie%alpha=.1_dp;tweedie%tol=1.e-10_dp;tweedie%max_iter=10000
 select case(k)
 case(1);allocate(base,source=reg)
 case(2);allocate(base,source=tree)
 case(3);allocate(base,source=logistic)
 case(4);allocate(base,source=tweedie)
 end select
 if(wm>0)fit_weight=w
 if(wm==2.and.(cv==0.or.scorer/=0))score_weight=w
 if(wm==2.and.scorer/=0)cv_weight=w
 name='auto'
 if(scorer==1)then
  if(classifier)then
   name='neg_log_loss'
  else
   name='neg_mean_squared_error'
  endif
 else if(scorer==2)then
  if(classifier)then
   name='roc_auc'
  else
   name='r2'
  endif
 else if(scorer==3)then
  name='accuracy'
 endif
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
 stored=csr_from_dense(x)
 if(storage==0)then
  if(classifier)then
   if(rank==0)then
    call prototype%fit(x,labels(:,1),fit_weight)
   else
    call prototype%fit(x,labels,fit_weight)
   endif
  else
   if(rank==0)then
    call prototype%fit(x,y(:,1),fit_weight)
   else
    call prototype%fit(x,y,fit_weight)
   endif
  endif
 else
  if(classifier)then
   if(rank==0)then
    call prototype%fit(stored,labels(:,1),fit_weight)
   else
    call prototype%fit(stored,labels,fit_weight)
   endif
  else
   if(rank==0)then
    call prototype%fit(stored,y(:,1),fit_weight)
   else
    call prototype%fit(stored,y,fit_weight)
   endif
  endif
 endif
 if(classifier)then
  before=real(prototype%predict_class_matrix(x),dp)
 else
  before=prototype%predict_matrix(x)
 endif
 if(cv==1)then
  allocate(rfecv::model)
  select type(model)
  type is(rfecv)
   splitter%n_splits=3;model%cv_splits=splitter%split(n);model%scoring=name
  end select
 else
  allocate(rfe::model);model%n_features_to_select=2
 endif
 model%importance_getter=path
 if(config==1)model%step=.4_dp
 select case(storage)
 case(0)
  if(rank==0)then
   call model%fit(x,y(:,1),prototype,sample_weight=fit_weight,cv_sample_weight=cv_weight)
  else
   call model%fit(x,y,prototype,sample_weight=fit_weight,cv_sample_weight=cv_weight)
  endif
 case(1)
  if(rank==0)then
   call model%fit(stored,y(:,1),prototype,sample_weight=fit_weight,cv_sample_weight=cv_weight)
  else
   call model%fit(stored,y,prototype,sample_weight=fit_weight,cv_sample_weight=cv_weight)
  endif
 case(2)
  if(rank==0)then
   call model%fit(csc_from_csr(stored),y(:,1),prototype,sample_weight=fit_weight,cv_sample_weight=cv_weight)
  else
   call model%fit(csc_from_csr(stored),y,prototype,sample_weight=fit_weight,cv_sample_weight=cv_weight)
  endif
 end select
 call get_command_argument(2,arg);open(newunit=output,file=trim(arg),status='replace')
 call emit('support',real(merge(1,0,model%support_),dp));call emit('ranking',real(model%ranking_,dp))
 call emit('features',real([model%n_features_,model%n_features_in_],dp))
 z=model%predict_matrix(x);call emit('prediction',reshape(z,[size(z)]))
 if(rank==0)then
  score=model%score(x,y(:,1),score_weight)
 else
  score=model%score(x,y,score_weight)
 endif
 call emit('score',[score])
 if(outputs==1.and.classifier)then
  z=model%predict_proba(x);call emit('proba',reshape(z,[size(z)]))
  if(k==3)then
   z=model%decision_function(x);call emit('decision',reshape(z,[size(z)]))
  endif
 endif
 z=model%transform(x);call emit('dense',reshape(z,[size(z)]))
 reduced=model%transform(stored);z=reduced%to_dense();call emit('sparse',reshape(z,[size(z)]))
 z=model%inverse_transform(model%transform(x));call emit('inverse',reshape(z,[size(z)]))
 if(classifier)then
  after=real(prototype%predict_class_matrix(x),dp)
 else
  after=prototype%predict_matrix(x)
 endif
 call emit('before',reshape(before,[size(before)]));call emit('after',reshape(after,[size(after)]))
 select type(model)
 type is(rfecv)
  call emit('counts',real(model%cv_results_%n_features,dp))
  call emit('mean',model%cv_results_%mean_test_score);call emit('std',model%cv_results_%std_test_score)
  call emit('split',reshape(model%cv_results_%split_test_score,[size(model%cv_results_%split_test_score)]))
 end select
 close(output)
 contains
 subroutine emit(name,values)
 character(*),intent(in)::name
 real(dp),intent(in)::values(:)
 write(output,'(a,*(1x,es25.16e3))')name,values
 end subroutine
end program
