program reference_frozen_ensemble_selection_driver
 use sklearn,only:dp,frozen_estimator,sequential_feature_selector,decision_tree_regressor,decision_tree_classifier, &
 hist_gradient_boosting_regressor,hist_gradient_boosting_classifier,random_forest_regressor,random_forest_classifier, &
 bagging_regressor,bagging_classifier,extra_trees_regressor,extra_trees_classifier,csr_matrix,csr_from_dense,csc_from_csr
 implicit none
 type(decision_tree_regressor)::tr
 type(decision_tree_classifier)::tc
 type(hist_gradient_boosting_regressor)::hr
 type(hist_gradient_boosting_classifier)::hc
 type(random_forest_regressor)::fr
 type(random_forest_classifier)::fc
 type(bagging_regressor)::br
 type(bagging_classifier)::bc
 type(extra_trees_regressor)::er
 type(extra_trees_classifier)::ec
 class(*),allocatable,target::base
 type(frozen_estimator),target::frozen
 type(frozen_estimator)::outer
 type(sequential_feature_selector)::selector
 type(csr_matrix)::stored,selected
 real(dp),allocatable::x(:,:),y(:),w(:),train(:,:),z(:,:),before(:),prob(:,:)
 integer,allocatable::labels(:)
 integer::n,p,k,width,direction,scoring,storage,nested,input,output,i,count
 character(512)::arg
 call get_command_argument(1,arg);open(newunit=input,file=trim(arg),status='old')
 read(input,*)n,p,k,width,direction,scoring,storage,nested,count
 allocate(x(n,p),y(n),w(n),labels(n))
 do i=1,n;read(input,*)x(i,:),y(i),labels(i),w(i);enddo
 close(input);train=x(:,p-width+1:p)
 call get_command_argument(2,arg);open(newunit=output,file=trim(arg),status='replace')
 tr%max_depth=4;tr%random_state=7;tc%max_depth=4;tc%random_state=7
 hr%max_iter=3;hr%min_samples_leaf=3;hr%max_leaf_nodes=7;hr%random_state=7
 hc%max_iter=3;hc%min_samples_leaf=3;hc%max_leaf_nodes=7;hc%random_state=7
 fr%n_estimators=3;fr%max_depth=4;fr%random_state=7
 fc%n_estimators=3;fc%max_depth=4;fc%random_state=7
 br%n_estimators=3;br%random_state=7;bc%n_estimators=3;bc%random_state=7
 er%n_estimators=3;er%max_depth=4;er%random_state=7
 ec%n_estimators=3;ec%max_depth=4;ec%random_state=7
 select case(k)
 case(1);allocate(base,source=tr)
 case(2);allocate(base,source=tc)
 case(3);allocate(base,source=hr)
 case(4);allocate(base,source=hc)
 case(5);allocate(base,source=fr)
 case(6);allocate(base,source=fc)
 case(7);allocate(base,source=br)
 case(8);allocate(base,source=bc)
 case(9);allocate(base,source=er)
 case(10);allocate(base,source=ec)
 end select
 select type(base)
 type is(decision_tree_regressor);call base%fit(train,y,sample_weight=w)
 type is(decision_tree_classifier);call base%fit(train,labels,sample_weight=w)
 type is(hist_gradient_boosting_regressor);call base%fit(train,y,sample_weight=w)
 type is(hist_gradient_boosting_classifier);call base%fit(train,labels,sample_weight=w)
 type is(random_forest_regressor);call base%fit(train,y,sample_weight=w)
 type is(random_forest_classifier);call base%fit(train,labels,sample_weight=w)
 type is(bagging_regressor);call base%fit(train,y,sample_weight=w)
 type is(bagging_classifier);call base%fit(train,labels,sample_weight=w)
 type is(extra_trees_regressor);call base%fit(train,y,sample_weight=w)
 type is(extra_trees_classifier);call base%fit(train,labels,sample_weight=w)
 end select
 call frozen%set_params(base)
 if(nested==1)then
  call outer%set_params(frozen)
 else
  call outer%set_params(base)
 endif
 call emit('features',real([outer%bridge_features(),outer%bridge_kind()],dp))
 call emit('methods',real(merge(1,0,[outer%has_method('predict_proba'),outer%has_method('predict_log_proba'),outer%has_method('decision_function')]),dp))
 if(mod(k,2)==0)then
  call emit('before',real(outer%predict_class(train),dp));prob=outer%predict_proba(train)
  call emit('proba',reshape(prob,[size(prob)]));call emit('classes',real(outer%get_classes(),dp))
  if(outer%has_method('predict_log_proba'))then
   z=outer%predict_log_proba(train);call emit('log_proba',reshape(z,[size(z)]))
  endif
  if(outer%has_method('decision_function'))then
   z=outer%decision_function(train);call emit('decision',reshape(z,[size(z)]))
  endif
 else
  before=outer%predict(train);call emit('before',before)
 endif
 allocate(selector%estimator,source=outer);selector%cv=3;selector%n_features_to_select=count
 if(direction==2)selector%direction='backward'
 select case(scoring)
 case(0);selector%scoring='auto'
 case(1);selector%scoring='neg_mean_squared_error'
 case(2);selector%scoring='roc_auc'
 case(3);selector%scoring='neg_log_loss'
 end select
 stored=csr_from_dense(x)
 if(mod(k,2)==0)then
  select case(storage)
  case(0);call selector%fit(x,labels)
  case(1);call selector%fit(stored,labels)
  case(2);call selector%fit(csc_from_csr(stored),labels)
  end select
 else
  select case(storage)
  case(0);call selector%fit(x,y)
  case(1);call selector%fit(stored,y)
  case(2);call selector%fit(csc_from_csr(stored),y)
  end select
 endif
 call emit('support',real(merge(1,0,selector%support_),dp))
 z=selector%transform(x);call emit('transform',reshape(z,[size(z)]))
 selected=selector%transform(stored);z=selected%to_dense();call emit('sparse',reshape(z,[size(z)]))
 if(mod(k,2)==0)then
  call emit('after',real(outer%predict_class(train),dp))
 else
  call emit('after',outer%predict(train))
 endif
 close(output)
 contains
 subroutine emit(name,a)
 character(*),intent(in)::name
 real(dp),intent(in)::a(:)
 write(output,'(a,*(1x,es25.16e3))')name,a
 end subroutine
end program
