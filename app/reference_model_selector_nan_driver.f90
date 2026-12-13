program reference_model_selector_nan_driver
 use sklearn,only:dp,select_from_model,decision_tree_regressor,decision_tree_classifier,hist_gradient_boosting_regressor, &
 hist_gradient_boosting_classifier,random_forest_regressor,random_forest_classifier,bagging_regressor,bagging_classifier,ridge, &
 csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
 implicit none
 type(select_from_model)::model
 type(decision_tree_regressor)::tr
 type(decision_tree_classifier)::tc
 type(hist_gradient_boosting_regressor)::hr
 type(hist_gradient_boosting_classifier)::hc
 type(random_forest_regressor)::fr
 type(random_forest_classifier)::fc
 type(bagging_regressor)::br
 type(bagging_classifier)::bc
 type(ridge)::reg
 class(*),allocatable::base
 type(csr_matrix)::stored,selected
 type(csc_matrix)::columns,restored
 real(dp),allocatable::x(:,:),y(:,:),w(:),z(:,:),q(:,:)
 integer,allocatable::labels(:,:),ids(:)
 integer::n,p,k,outputs,storage,prefit,cap,input,output,i,j
 character(512)::arg
 call get_command_argument(1,arg);open(newunit=input,file=trim(arg),status='old')
 read(input,*)n,p,k,outputs,storage,prefit,cap
 allocate(x(n,p),y(n,outputs),w(n),labels(n,outputs))
 do i=1,n;read(input,*)x(i,:),y(i,:),w(i);enddo
 labels=int(y);close(input)
 call get_command_argument(2,arg);open(newunit=output,file=trim(arg),status='replace')
 tr%max_depth=4;tr%random_state=7;tc%max_depth=4;tc%random_state=7
 hr%max_iter=3;hr%min_samples_leaf=3;hr%max_leaf_nodes=7;hr%random_state=7;hr%warm_start=.true.
 hc%max_iter=3;hc%min_samples_leaf=3;hc%max_leaf_nodes=7;hc%random_state=7;hc%warm_start=.true.
 fr%max_depth=4;fr%n_estimators=3;fr%random_state=7;fr%warm_start=.true.
 fc%max_depth=4;fc%n_estimators=3;fc%random_state=7;fc%warm_start=.true.
 br%n_estimators=3;br%random_state=7;br%warm_start=.true.
 bc%n_estimators=3;bc%random_state=7;bc%warm_start=.true.
 reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 select case(k)
 case(1);allocate(base,source=tr)
 case(2);allocate(base,source=tc)
 case(3);allocate(base,source=hr)
 case(4);allocate(base,source=hc)
 case(5);allocate(base,source=fr)
 case(6);allocate(base,source=fc)
 case(7);allocate(base,source=br)
 case(8);allocate(base,source=bc)
 case(9);allocate(base,source=reg)
 end select
 select type(base)
 class is(decision_tree_regressor);call base%fit(x,y,sample_weight=w)
 class is(decision_tree_classifier);call base%fit(x,labels,sample_weight=w)
 type is(hist_gradient_boosting_regressor);call base%fit(x,y(:,1),sample_weight=w)
 type is(hist_gradient_boosting_classifier);call base%fit(x,labels(:,1),sample_weight=w)
 class is(random_forest_regressor);call base%fit(x,y,sample_weight=w)
 class is(random_forest_classifier);call base%fit(x,labels,sample_weight=w)
 type is(bagging_regressor);call base%fit(x,y,sample_weight=w)
 type is(bagging_classifier);call base%fit(x,labels(:,1),sample_weight=w)
 type is(ridge);call base%fit(x,y,sample_weight=w)
 end select
 if(any(k==[3,4,7,8]))then
  model%importance_getter='callback';model%importance_func=>importance
 endif
 model%threshold='median'
 if(cap==1)model%max_features=2
 if(prefit==1)model%prefit=.true.
 stored=csr_from_dense(x);columns=csc_from_csr(stored)
 if(model%prefit)then
  if(storage==0)then
   call model%fit(x(:1,:2),estimator=base)
  else if(storage==1)then
   call model%fit(csr_from_dense(x(:1,:2)),estimator=base)
  else
   call model%fit(csc_from_csr(csr_from_dense(x(:1,:2))),estimator=base)
  endif
 else if(mod(k,2)==0)then
  select case(storage)
  case(0);call model%fit(x,labels,estimator=base,sample_weight=w)
  case(1);call model%fit(stored,labels,estimator=base,sample_weight=w)
  case(2);call model%fit(columns,labels,estimator=base,sample_weight=w)
  end select
 else
  select case(storage)
  case(0);call model%fit(x,y,estimator=base,sample_weight=w)
  case(1);call model%fit(stored,y,estimator=base,sample_weight=w)
  case(2);call model%fit(columns,y,estimator=base,sample_weight=w)
  end select
 endif
 call emit('support',real(merge(1,0,model%get_support()),dp))
 call emit('importance',model%feature_importances());call emit('threshold',[model%threshold_value()])
 call emit('features',real([model%n_features_in_],dp))
 z=model%transform(x);call emit('transform',reshape(z,[size(z)]))
 selected=model%transform(stored);z=selected%to_dense();call emit('csr',reshape(z,[size(z)]))
 selected=model%transform(columns);z=selected%to_dense();call emit('csc',reshape(z,[size(z)]))
 restored=model%inverse_transform(selected);z=restored%to_dense();call emit('inverse_sparse',reshape(z,[size(z)]))
 q=x;where(ieee_is_nan(q))q=0
 z=model%inverse_transform(model%transform(q));call emit('inverse_dense',reshape(z,[size(z)]))
 if(k/=9)then
  ids=model%get_support_indices();q=x
  q(1,ids(1))=ieee_value(0._dp,ieee_positive_inf);q(2,ids(size(ids)))=ieee_value(0._dp,ieee_quiet_nan)
  z=model%transform(q);call emit('nonfinite',reshape(z,[size(z)]))
 endif
 close(output)
 contains
 subroutine importance(estimator,values,matrix)
 class(*),intent(in)::estimator
 real(dp),allocatable,intent(out)::values(:,:)
 logical,intent(out)::matrix
 integer::width,j
 width=0
 select type(estimator)
 type is(hist_gradient_boosting_regressor);width=estimator%n_features_in_
 type is(hist_gradient_boosting_classifier);width=estimator%n_features_in_
 type is(bagging_regressor);width=estimator%n_features_in_
 type is(bagging_classifier);width=estimator%n_features_in_
 end select
 allocate(values(1,width));values(1,:)=[(real(j,dp),j=1,width)];matrix=.false.
 end subroutine
 subroutine emit(name,values)
 character(*),intent(in)::name
 real(dp),intent(in)::values(:)
 write(output,'(a,*(1x,es25.16e3))')name,values
 end subroutine
end program
