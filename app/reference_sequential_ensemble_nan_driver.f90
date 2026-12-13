program reference_sequential_ensemble_nan_driver
 use sklearn,only:dp,sequential_feature_selector,decision_tree_regressor,decision_tree_classifier, &
 hist_gradient_boosting_regressor,hist_gradient_boosting_classifier,bagging_regressor,bagging_classifier,ridge, &
 csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
 implicit none
 type(sequential_feature_selector)::model
 type(decision_tree_regressor)::tr
 type(decision_tree_classifier)::tc
 type(hist_gradient_boosting_regressor)::hr
 type(hist_gradient_boosting_classifier)::hc
 type(bagging_regressor)::br
 type(bagging_classifier)::bc
 type(ridge)::reg
 class(*),allocatable::base
 real(dp),allocatable::x(:,:),y(:),ym(:,:),w(:),q(:,:),z(:,:)
 integer,allocatable::labels(:),ids(:)
 type(csr_matrix)::stored,selected
 type(csc_matrix)::columns,restored
 integer::input,output,n,p,k,storage,direction,pretrained,scoring,i
 character(512)::arg
 call get_command_argument(1,arg);open(newunit=input,file=trim(arg),status='old')
 read(input,*)n,p,k,storage,direction,pretrained,scoring
 allocate(x(n,p),y(n),ym(n,2),w(n),labels(n))
 do i=1,n;read(input,*)x(i,:),y(i),ym(i,2),labels(i),w(i);enddo
 ym(:,1)=y;close(input)
 call get_command_argument(2,arg);open(newunit=output,file=trim(arg),status='replace')
 tr%max_depth=4;tr%random_state=7;tc%max_depth=4;tc%random_state=7
 hr%max_iter=3;hr%min_samples_leaf=3;hr%max_leaf_nodes=7;hr%random_state=7;hr%warm_start=.true.
 hc%max_iter=3;hc%min_samples_leaf=3;hc%max_leaf_nodes=7;hc%random_state=7;hc%warm_start=.true.
 br%n_estimators=3;br%random_state=7;br%warm_start=.true.
 bc%n_estimators=3;bc%random_state=7;bc%warm_start=.true.
 reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 if(k==7)allocate(br%estimator,source=reg)
 if(k==8)then
  tr%criterion='absolute_error';allocate(br%estimator,source=tr)
 endif
 select case(k)
 case(1);allocate(base,source=tr)
 case(2);allocate(base,source=tc)
 case(3);allocate(base,source=hr)
 case(4);allocate(base,source=hc)
 case(5,7,8,9);allocate(base,source=br)
 case(6);allocate(base,source=bc)
 end select
 if(pretrained==1)then
  select type(base)
  type is(decision_tree_regressor);call base%fit(x,y,sample_weight=w)
  type is(decision_tree_classifier);call base%fit(x,labels,sample_weight=w)
  type is(hist_gradient_boosting_regressor);call base%fit(x,y,sample_weight=w)
  type is(hist_gradient_boosting_classifier);call base%fit(x,labels,sample_weight=w)
  type is(bagging_regressor)
   if(k==9)then
    call base%fit(x,ym,sample_weight=w)
   else
    call base%fit(x,y,sample_weight=w)
   endif
  type is(bagging_classifier);call base%fit(x,labels,sample_weight=w)
  end select
 endif
 allocate(model%estimator,source=base);model%cv=3;model%n_features_to_select=2
 if(direction==2)model%direction='backward'
 select case(scoring)
 case(0);model%scoring='auto'
 case(1);model%scoring='neg_mean_squared_error'
 case(2);model%scoring='roc_auc'
 case(3);model%scoring='neg_log_loss'
 end select
 stored=csr_from_dense(x);columns=csc_from_csr(stored)
 if(k==9)then
  select case(storage)
  case(0);call model%fit(x,ym)
  case(1);call model%fit(stored,ym)
  case(2);call model%fit(columns,ym)
  end select
 else if(any(k==[2,4,6]))then
  select case(storage)
  case(0);call model%fit(x,labels)
  case(1);call model%fit(stored,labels)
  case(2);call model%fit(columns,labels)
  end select
 else
  select case(storage)
  case(0);call model%fit(x,y)
  case(1);call model%fit(stored,y)
  case(2);call model%fit(columns,y)
  end select
 endif
 call emit('support',real(merge(1,0,model%support_),dp))
 call emit('shape',real([model%n_features_in_,model%n_features_to_select_],dp))
 z=model%transform(x);call emit('transform',reshape(z,[size(z)]))
 selected=model%transform(stored);z=selected%to_dense();call emit('transform_csr',reshape(z,[size(z)]))
 selected=model%transform(columns);z=selected%to_dense();call emit('transform_csc',reshape(z,[size(z)]))
 restored=model%inverse_transform(selected);z=restored%to_dense();call emit('inverse_sparse',reshape(z,[size(z)]))
 q=x;where(ieee_is_nan(q))q=0
 z=model%inverse_transform(model%transform(q));call emit('inverse_dense',reshape(z,[size(z)]))
 if(.not.any(k==[7,8]))then
  ids=model%get_support_indices()
  q=x;q(1,ids(1))=ieee_value(0._dp,ieee_positive_inf);q(2,ids(size(ids)))=ieee_value(0._dp,ieee_quiet_nan)
  z=model%transform(q);call emit('nonfinite_dense',reshape(z,[size(z)]))
  selected=model%transform(csr_from_dense(q));z=selected%to_dense();call emit('nonfinite_csr',reshape(z,[size(z)]))
 endif
 close(output)
 contains
 subroutine emit(name,a)
 character(*),intent(in)::name
 real(dp),intent(in)::a(:)
 write(output,'(a,*(1x,es25.16e3))')name,a
 end subroutine
end program
