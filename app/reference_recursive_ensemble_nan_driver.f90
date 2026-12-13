program reference_recursive_ensemble_nan_driver
 use sklearn,only:dp,rfe,rfecv,hist_gradient_boosting_regressor,hist_gradient_boosting_classifier, &
 bagging_regressor,bagging_classifier,decision_tree_regressor,ridge,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 type(rfe)::plain
 type(rfecv)::cv
 type(hist_gradient_boosting_regressor)::hr
 type(hist_gradient_boosting_classifier)::hc
 type(bagging_regressor)::br
 type(bagging_classifier)::bc
 type(decision_tree_regressor)::tr
 type(ridge)::reg
 class(*),allocatable::base
 real(dp),allocatable::x(:,:),y(:),ym(:,:),w(:)
 integer,allocatable::labels(:)
 integer::k,kind,n,p,i,input,output,storage,pretrained
 type(csr_matrix)::stored
 type(csc_matrix)::columns
 character(512)::arg
 call get_command_argument(1,arg);open(newunit=input,file=trim(arg),status='old')
 read(input,*)n,p,k,kind,storage,pretrained
 allocate(x(n,p),y(n),ym(n,2),w(n),labels(n))
 do i=1,n;read(input,*)x(i,:),y(i),ym(i,2),labels(i),w(i);enddo
 ym(:,1)=y;close(input)
 call get_command_argument(2,arg);open(newunit=output,file=trim(arg),status='replace')
 hr%max_iter=3;hr%min_samples_leaf=3;hr%max_leaf_nodes=7;hr%random_state=7;hr%warm_start=.true.
 hc%max_iter=3;hc%min_samples_leaf=3;hc%max_leaf_nodes=7;hc%random_state=7;hc%warm_start=.true.
 br%n_estimators=3;br%random_state=7;br%warm_start=.true.
 bc%n_estimators=3;bc%random_state=7;bc%warm_start=.true.
 reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 tr%max_depth=4;tr%random_state=7
 if(k==6)then
  tr%criterion='absolute_error';allocate(br%estimator,source=tr)
 else if(k==7)then
  allocate(br%estimator,source=reg)
 else if(k==8)then
  if(pretrained==1)call hc%fit(x,labels,sample_weight=w)
  allocate(bc%estimator,source=hc)
 endif
 select case(k)
 case(1);allocate(base,source=hr)
 case(2);allocate(base,source=hc)
 case(3,5,6,7);allocate(base,source=br)
 case(4,8);allocate(base,source=bc)
 end select
 if(pretrained==1)then
  select type(base)
  type is(hist_gradient_boosting_regressor);call base%fit(x,y,sample_weight=w)
  type is(hist_gradient_boosting_classifier);call base%fit(x,labels,sample_weight=w)
  type is(bagging_regressor)
   if(k==5)then
    call base%fit(x,ym,sample_weight=w)
   else
    call base%fit(x,y,sample_weight=w)
   endif
  type is(bagging_classifier);call base%fit(x,labels,sample_weight=w)
  end select
 endif
 stored=csr_from_dense(x);columns=csc_from_csr(stored)
 plain%importance_getter='callback';plain%importance_function=>importance
 cv%importance_getter='callback';cv%importance_function=>importance
 if(kind==1)then
  plain%n_features_to_select=2;call evaluate(plain)
 else
  cv%cv=3;cv%scoring='neg_mean_squared_error'
  if(kind==3)cv%scoring='roc_auc'
  if(kind==4)cv%scoring='neg_log_loss'
  call evaluate(cv)
 endif
 close(output)
 contains
 subroutine importance(model,raw)
 class(*),intent(in)::model
 real(dp),allocatable,intent(out)::raw(:,:)
 integer::p,j
 p=0
 select type(model)
 type is(hist_gradient_boosting_regressor);p=model%n_features_in_
 type is(hist_gradient_boosting_classifier);p=model%n_features_in_
 type is(bagging_regressor);p=model%n_features_in_
 type is(bagging_classifier);p=model%n_features_in_
 end select
 allocate(raw(1,p));raw(1,:)=[(real(j,dp),j=1,p)]
 end subroutine
 subroutine emit(name,a)
 character(*),intent(in)::name
 real(dp),intent(in)::a(:)
 write(output,'(a,*(1x,es25.16e3))')name,a
 end subroutine
 subroutine evaluate(model)
 class(rfe),intent(inout)::model
 real(dp),allocatable::z(:,:),pred(:,:),q(:,:)
 type(csr_matrix)::selected
 type(csc_matrix)::restored
 if(k==5)then
  select case(storage)
  case(0)
   if(kind==1)then
    call model%fit(x,ym,base,sample_weight=w)
   else
    call model%fit(x,ym,base)
   endif
  case(1)
   if(kind==1)then
    call model%fit(stored,ym,base,sample_weight=w)
   else
    call model%fit(stored,ym,base)
   endif
  case(2)
   if(kind==1)then
    call model%fit(columns,ym,base,sample_weight=w)
   else
    call model%fit(columns,ym,base)
   endif
  end select
  pred=model%predict_matrix(x)
  call emit('predict',reshape(pred,[size(pred)]))
  call emit('score',[model%score(x,ym,w)])
 else if(any(k==[2,4,8]))then
  select case(storage)
  case(0)
   if(kind==1)then
    call model%fit(x,labels,base,sample_weight=w)
   else
    call model%fit(x,labels,base)
   endif
  case(1)
   if(kind==1)then
    call model%fit(stored,labels,base,sample_weight=w)
   else
    call model%fit(stored,labels,base)
   endif
  case(2)
   if(kind==1)then
    call model%fit(columns,labels,base,sample_weight=w)
   else
    call model%fit(columns,labels,base)
   endif
  end select
  call emit('predict',real(model%predict_classes(x),dp))
  call emit('score',[model%score(x,labels,w)])
  z=model%predict_proba(x);call emit('proba',reshape(z,[size(z)]))
  if(k==2.or.k==8)then
   z=model%decision_function(x);call emit('decision',reshape(z,[size(z)]))
  endif
  if(k==4.or.k==8)then
   z=model%predict_log_proba(x);call emit('log_proba',reshape(z,[size(z)]))
  endif
 else
  select case(storage)
  case(0)
   if(kind==1)then
    call model%fit(x,y,base,sample_weight=w)
   else
    call model%fit(x,y,base)
   endif
  case(1)
   if(kind==1)then
    call model%fit(stored,y,base,sample_weight=w)
   else
    call model%fit(stored,y,base)
   endif
  case(2)
   if(kind==1)then
    call model%fit(columns,y,base,sample_weight=w)
   else
    call model%fit(columns,y,base)
   endif
  end select
  call emit('predict',model%predict(x))
  call emit('score',[model%score(x,y,w)])
 endif
 call emit('support',real(merge(1,0,model%support_),dp))
 call emit('ranking',real(model%ranking_,dp))
 z=model%transform(x);call emit('transform',reshape(z,[size(z)]))
 if(.not.any(k==[6,7]))then
  q=x;q(1,1)=ieee_value(0._dp,ieee_positive_inf);q(2,2)=ieee_value(0._dp,ieee_quiet_nan)
  z=model%transform(q);call emit('nonfinite_dense',reshape(z,[size(z)]))
  selected=model%transform(csr_from_dense(q));z=selected%to_dense();call emit('nonfinite_csr',reshape(z,[size(z)]))
  selected=model%transform(csc_from_csr(csr_from_dense(q)));z=selected%to_dense();call emit('nonfinite_csc',reshape(z,[size(z)]))
  restored=model%inverse_transform(selected);z=restored%to_dense();call emit('inverse_csr',reshape(z,[size(z)]))
 endif
 select type(model)
 class is(rfecv)
 call emit('cv_mean',model%cv_results_%mean_test_score)
 call emit('cv_std',model%cv_results_%std_test_score)
 call emit('cv_counts',real(model%cv_results_%n_features,dp))
 end select
 end subroutine
end program
