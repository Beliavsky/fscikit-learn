program test_bagging_composition
 use sklearn_common,only:dp,require
 use sklearn_bagging,only:bagging_classifier,bagging_regressor,reset_bagging_fit
 use sklearn_pipeline,only:pipeline
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_preprocessing,only:maxabs_scaler,standard_scaler
 use sklearn_function_transformer,only:function_transformer
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_search,only:grid_search_cv,param
 use sklearn_matrix_models,only:matrix_model_classifier
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 use sklearn_parameter_space,only:parameter_set
 use sklearn_tree,only:decision_tree_classifier,decision_tree_regressor,extra_tree_classifier,extra_tree_regressor
 use sklearn_linear_model,only:linear_regression,ridge,elastic_net,perceptron
 use sklearn_naive_bayes,only:multinomial_nb,gaussian_nb
 use sklearn_sgd,only:sgd_classifier,sgd_regressor
 use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor
 use sklearn_dummy,only:dummy_classifier,dummy_regressor
 use sklearn_adaboost,only:adaboost_classifier
 use sklearn_adaboost_regression,only:adaboost_regressor
 use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier,gradient_boosting_regressor
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite,ieee_is_negative
 implicit none
 type(bagging_classifier)::classifier
 type(bagging_regressor)::regressor
 class(*),allocatable::base,workflow
 type(grid_search_cv)::search
 real(dp)::x(24,5),y(24),w(24),q(7,5),maximum=0
 integer::labels(24),kind,code,wrapper,storage,weighted,seed,sampling,prefit,accepted,decision, &
   cases,c,u,groups=0,nans=0,infinities=0,i,j
 type(csr_matrix)::train,query
 real(dp),allocatable::a(:,:),v(:)
 character(512)::arg
 call get_command_argument(1,arg)
 if(trim(arg)=='memory')then
   call memory();stop
 end if
 if(trim(arg)=='nested_unallocated'.or.trim(arg)=='matrix_targets'.or.trim(arg)=='reg_matrix'.or. &
    trim(arg)=='no_decision'.or.trim(arg)=='invalid_samples'.or.trim(arg)=='unsupported_sparse')then
   call guard(trim(arg));error stop 'unsupported Bagging composition accepted'
 end if
 if(len_trim(arg)==0)then
   call smoke();print *,'bagging composition native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
   read(u,*)kind,code,wrapper,storage,weighted,seed,sampling,prefit,accepted,decision
   read(u,*)x;read(u,*)y;read(u,*)labels;read(u,*)w;read(u,*)q
   train=csr_from_dense(x);query=csr_from_dense(q)
   call make_base(mod(kind,2)==0,code,base)
   call configure()
   if(prefit==1)then
     classifier%n_estimators=2;regressor%n_estimators=2
     if(mod(kind,2)==0)then
       if(weighted==1)then
         call classifier%fit(2*x,cshift(labels,1),sample_weight=w)
       else
         call classifier%fit(2*x,cshift(labels,1))
       end if
     else
       if(weighted==1)then
         call regressor%fit(2*x,y+50,sample_weight=w)
       else
         call regressor%fit(2*x,y+50)
       end if
     end if
     classifier%n_estimators=4;regressor%n_estimators=4
   end if
   call build_workflow()
   if(kind>=3)then
     call grid_case()
   else
     if(weighted==1)then
       call fit_workflow(w)
     else
       call fit_workflow()
     end if
     call require(accepted==1,'Source-rejected Bagging composition accepted')
     call check_responses(workflow)
     call inspect(workflow)
   end if
   if(allocated(workflow))deallocate(workflow)
 end do
 close(u)
 print *,'bagging composition Source passed',cases,groups,maximum,nans,infinities
contains
 subroutine configure()
   classifier=bagging_classifier();regressor=bagging_regressor()
   classifier%n_estimators=4;regressor%n_estimators=4
   classifier%random_state=seed;regressor%random_state=seed
   classifier%warm_start=prefit==1;regressor%warm_start=prefit==1
   allocate(classifier%estimator,source=base);allocate(regressor%estimator,source=base)
   if(sampling==0)then
     classifier%max_samples_fraction=.75_dp;regressor%max_samples_fraction=.75_dp
     classifier%max_features_fraction=.6_dp;regressor%max_features_fraction=.6_dp
   else
     classifier%max_samples=13;regressor%max_samples=13
     classifier%max_features=5;regressor%max_features=5
     classifier%bootstrap_features=.true.;regressor%bootstrap_features=.true.
     if(sampling==2)then
       classifier%bootstrap=.false.;regressor%bootstrap=.false.
       classifier%bootstrap_features=.false.;regressor%bootstrap_features=.false.
       classifier%max_features=3;regressor%max_features=3
     end if
   end if
 end subroutine
 subroutine build_workflow()
   type(pipeline)::pipe,inner
   type(transformed_target_regressor)::target
   type(maxabs_scaler)::scale
   type(standard_scaler)::target_scale
   type(function_transformer)::encode
   class(*),allocatable::tail
   if(mod(kind,2)==0)then
     allocate(tail,source=classifier)
   else
     allocate(tail,source=regressor)
   end if
   if(wrapper==3.or.wrapper==4)then
     allocate(target%regressor,source=tail);allocate(target%transformer,source=target_scale)
     deallocate(tail);allocate(tail,source=target)
   end if
   if(wrapper==3.or.wrapper==5)then
     allocate(workflow,source=tail);return
   end if
   encode%func_dense_to_csr=>to_sparse;encode%func_csr=>sparse_identity;encode%check_inverse=.false.
   encode%feature_names_out='one-to-one'
   if(wrapper==2)then
     allocate(inner%steps(2));inner%steps(1)%name='encode';inner%steps(2)%name='scale'
     allocate(inner%steps(1)%model,source=encode);allocate(inner%steps(2)%model,source=scale)
     allocate(pipe%steps(2));pipe%steps(1)%name='inner';pipe%steps(2)%name='bag'
     allocate(pipe%steps(1)%model,source=inner)
   else if(wrapper==1.or.wrapper==4)then
     allocate(pipe%steps(3));pipe%steps(1)%name='encode';pipe%steps(2)%name='scale';pipe%steps(3)%name='bag'
     allocate(pipe%steps(1)%model,source=encode);allocate(pipe%steps(2)%model,source=scale)
   else
     allocate(pipe%steps(2));pipe%steps(1)%name='scale';pipe%steps(2)%name='bag'
     allocate(pipe%steps(1)%model,source=scale)
   end if
   allocate(pipe%steps(size(pipe%steps))%model,source=tail);allocate(workflow,source=pipe)
 end subroutine
 subroutine fit_workflow(weights)
   real(dp),optional,intent(in)::weights(:)
   select type(model=>workflow)
   type is(pipeline)
     if(mod(kind,2)==0)then
       select case(storage)
       case(0);call model%fit(x,labels,weights)
       case(1);call model%fit(train,labels,weights)
       case(2);call model%fit(x,reshape(labels,[24,1]),weights)
       case(3);call model%fit(train,reshape(labels,[24,1]),weights)
       end select
     else
       select case(storage)
       case(0);call model%fit(x,y,weights)
       case(1);call model%fit(train,y,weights)
       case(2);call model%fit(x,reshape(y,[24,1]),weights)
       case(3);call model%fit(train,reshape(y,[24,1]),weights)
       end select
     end if
   type is(transformed_target_regressor)
     if(mod(storage,2)==0)then
       call model%fit(x,y,weights)
     else
       call model%fit(train,y,weights)
     end if
   type is(bagging_classifier)
     if(mod(storage,2)==0)then
       call model%fit(x,labels,sample_weight=weights)
     else
       call model%fit(train,labels,sample_weight=weights)
     end if
   type is(bagging_regressor)
     if(mod(storage,2)==0)then
       call model%fit(x,y,sample_weight=weights)
     else
       call model%fit(train,y,sample_weight=weights)
     end if
   end select
 end subroutine
 subroutine check_responses(object)
   class(*),intent(in)::object
   select type(model=>object)
   type is(pipeline)
     if(mod(kind,2)==0)then
       call check(real(model%predict_class(q),dp),'dense labels');call check(real(model%predict_class(query),dp),'CSR labels')
       a=model%predict_proba(q);call check(reshape(a,[size(a)]),'dense probabilities')
       a=model%predict_proba(query);call check(reshape(a,[size(a)]),'CSR probabilities')
       a=model%predict_log_proba(q);call check(reshape(a,[size(a)]),'dense log probabilities')
       a=model%predict_log_proba(query);call check(reshape(a,[size(a)]),'CSR log probabilities')
       if(decision==1)then
         a=model%decision_function(q);call check(reshape(a,[size(a)]),'dense decisions')
         a=model%decision_function(query);call check(reshape(a,[size(a)]),'CSR decisions')
       end if
       call check([model%score(q,labels(:7),w(:7)),model%score(query,labels(:7),w(:7))],'weighted classification scores')
     else
       call check(model%predict(q),'dense prediction');call check(model%predict(query),'CSR prediction')
       call check([model%score(q,y(:7),w(:7)),model%score(query,y(:7),w(:7))],'weighted regression scores')
     end if
   type is(transformed_target_regressor)
     call check(model%predict(q),'dense target prediction');call check(model%predict(query),'CSR target prediction')
     call check([model%score(q,y(:7),w(:7)),model%score(query,y(:7),w(:7))],'target scores')
   type is(bagging_classifier)
     call check(real(model%predict(q),dp),'dense labels');call check(real(model%predict(query),dp),'CSR labels')
     a=model%predict_proba(q);call check(reshape(a,[size(a)]),'dense probabilities')
     a=model%predict_proba(query);call check(reshape(a,[size(a)]),'CSR probabilities')
     a=model%predict_log_proba(q);call check(reshape(a,[size(a)]),'dense log probabilities')
     a=model%predict_log_proba(query);call check(reshape(a,[size(a)]),'CSR log probabilities')
     if(decision==1)then
       a=model%decision_function(q);call check(reshape(a,[size(a)]),'dense decisions')
       a=model%decision_function(query);call check(reshape(a,[size(a)]),'CSR decisions')
     end if
     call check([model%score(q,labels(:7),w(:7)),model%score(query,labels(:7),w(:7))],'weighted classification scores')
   type is(bagging_regressor)
     call check(model%predict(q),'dense prediction');call check(model%predict(query),'CSR prediction')
     call check([model%score(q,y(:7),w(:7)),model%score(query,y(:7),w(:7))],'weighted regression scores')
   end select
 end subroutine
 recursive subroutine inspect(object)
   class(*),intent(in)::object
   select type(model=>object)
   type is(pipeline);call inspect(model%steps(size(model%steps))%model)
   type is(transformed_target_regressor);call inspect(model%regressor_)
   type is(bagging_classifier)
     call check(real(model%classes_,dp),'classes',.true.);call check(real(model%seeds_,dp),'seed history',.true.)
     do j=1,size(model%estimators_)
       call check(real(model%estimators_features_(j)%values,dp),'feature draws',.true.)
       call check(real(model%estimators_samples_(j)%values,dp),'sample history',.true.)
     end do
   type is(bagging_regressor)
     call check(real(model%seeds_,dp),'seed history',.true.)
     do j=1,size(model%estimators_)
       call check(real(model%estimators_features_(j)%values,dp),'feature draws',.true.)
       call check(real(model%estimators_samples_(j)%values,dp),'sample history',.true.)
     end do
   end select
 end subroutine
 subroutine grid_case()
   character(:),allocatable::prefix
   search=grid_search_cv();allocate(search%estimator,source=workflow)
   prefix='bag__';if(wrapper==5)prefix=''
   if(wrapper==4)prefix='bag__regressor__'
   if(wrapper==3)prefix='regressor__'
   allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
   search%param_grid(1)%axes(1)%name=prefix//'estimator__max_depth';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
   search%param_grid(1)%axes(2)%name=prefix//'n_estimators';search%param_grid(1)%axes(2)%values=[param(2),param(4)]
   if(sampling==2)then
     search%param_grid(1)%axes(1)%name=prefix//'max_features';search%param_grid(1)%axes(1)%values=[param(2),param(.6_dp)]
     search%param_grid(1)%axes(2)%name=prefix//'max_samples';search%param_grid(1)%axes(2)%values=[param(12),param(.6_dp)]
   end if
   search%cv=3;search%return_train_score=.true.;search%scoring='neg_mean_squared_error'
   if(mod(kind,2)==0)search%scoring='neg_log_loss'
   if(weighted==1)then
     if(mod(kind,2)==0)then
       call search%fit(x,labels,w)
     else
       call search%fit(x,y,w)
     end if
   else
     if(mod(kind,2)==0)then
       call search%fit(x,labels)
     else
       call search%fit(x,y)
     end if
   end if
   call require(accepted==1,'Source-rejected Bagging search accepted')
   call check([real(search%best_index_,dp),search%best_score_],'best candidate')
   call check(reshape(search%cv_results_%mean_test_score,[4]),'mean test')
   call check(reshape(search%cv_results_%std_test_score,[4]),'std test')
   call check(reshape(search%cv_results_%mean_train_score,[4]),'mean train')
   call check(reshape(real(search%cv_results_%rank_test_score,dp),[4]),'test ranks',.true.)
   call check_responses(search%best_estimator_);call inspect(search%best_estimator_)
 end subroutine
 subroutine check(actual,name,exact)
   real(dp),intent(in)::actual(:)
   character(*),intent(in)::name
   logical,optional,intent(in)::exact
   real(dp),allocatable::expected(:)
   real(dp)::error
   integer::n,k
   read(u,*)n;allocate(expected(n));read(u,*)expected
   call require(size(actual)==n,name//': shape')
   do k=1,n
     if(ieee_is_nan(expected(k)))then
       call require(ieee_is_nan(actual(k)),name//': NaN');nans=nans+1;cycle
     end if
     call require(.not.ieee_is_nan(actual(k)),name//': unexpected NaN')
     call require(ieee_is_finite(actual(k)).eqv.ieee_is_finite(expected(k)),name//': finite class')
     if(.not.ieee_is_finite(expected(k)))then
       call require(ieee_is_negative(actual(k)).eqv.ieee_is_negative(expected(k)),name//': infinity sign');infinities=infinities+1;cycle
     end if
     if(present(exact))then
       if(exact)call require(actual(k)==expected(k),name//': exact metadata')
     end if
     error=abs(actual(k)-expected(k))/(1+abs(expected(k)));maximum=max(maximum,error)
     if(error>3.e-8_dp)then
       print *,c,kind,code,wrapper,storage,weighted,seed,sampling,prefit,name,k,actual(k),expected(k),error
       error stop 'Bagging composition mismatch'
     end if
   end do
   groups=groups+1
 end subroutine
 function to_sparse(x)result(z)
   real(dp),intent(in)::x(:,:)
   type(csr_matrix)::z
   z=csr_from_dense(x)
 end function
 function sparse_identity(x)result(z)
   type(csr_matrix),intent(in)::x
   type(csr_matrix)::z
   z=x
 end function
 subroutine memory()
   type(pipeline)::model
   type(maxabs_scaler)::scale
   type(bagging_classifier)::bag
   type(dummy_classifier)::dummy
   type(perceptron)::linear
   type(csr_matrix)::wide
   real(dp),allocatable::response(:,:)
   integer,parameter::n=1000,p=20000
   integer::target(n),i
   wide%n_rows=n;wide%n_cols=p;allocate(wide%indptr(n+1),wide%indices(2*n),wide%data(2*n))
   do i=1,n
     wide%indptr(i)=2*i-1;wide%indices(2*i-1:2*i)=[1,p]
     wide%data(2*i-1:2*i)=[real(mod(i,17),dp),real(mod(i,23),dp)];target(i)=mod(i,2)
   end do
   wide%indptr(n+1)=2*n+1;bag%n_estimators=4;bag%max_features=2;bag%max_samples=500
   allocate(bag%estimator,source=dummy)
   allocate(model%steps(2));model%steps(1)%name='scale';model%steps(2)%name='bag'
   allocate(model%steps(1)%model,source=scale);allocate(model%steps(2)%model,source=bag)
   call model%fit(wide,target);response=model%predict_log_proba(wide)
   call require(all(ieee_is_finite(response)),'wide Bagging Pipeline logs')
   deallocate(bag%estimator);linear%max_iter=7;linear%tol=-1;allocate(bag%estimator,source=linear)
   deallocate(model%steps(2)%model);allocate(model%steps(2)%model,source=bag)
   call model%fit(wide,target);response=model%decision_function(wide)
   call require(all(ieee_is_finite(response)).and.all(shape(response)==[n,1]),'wide Bagging Pipeline decisions')
   print *,'wide bagging composition memory passed'
 end subroutine
 subroutine guard(mode)
   character(*),intent(in)::mode
   type(bagging_classifier)::bag
   type(bagging_regressor)::reg
   type(pipeline)::model
   type(gaussian_nb)::gaussian
   type(parameter_set)::parameters
   real(dp)::data(8,2)
   real(dp),allocatable::response(:,:)
   data=1
   if(mode=='nested_unallocated'.or.mode=='invalid_samples')then
     allocate(parameters%items(1))
     if(mode=='nested_unallocated')then
       parameters%items(1)%name='estimator__max_depth';parameters%items(1)%value=param(2)
     else
       parameters%items(1)%name='max_samples';parameters%items(1)%value=param(0)
     end if
     call set_search_params(bag,parameters);return
   end if
   allocate(model%steps(1));model%steps(1)%name='bag'
   if(mode=='reg_matrix')then
     block
       type(gradient_boosting_regressor)::scalar_base
       allocate(reg%estimator,source=scalar_base)
     end block
     allocate(model%steps(1)%model,source=reg)
     call model%fit(data,reshape([(real(i,dp),i=1,16)],[8,2]));return
   end if
   if(mode=='unsupported_sparse')allocate(bag%estimator,source=gaussian)
   allocate(model%steps(1)%model,source=bag)
   if(mode=='matrix_targets')then
     call model%fit(data,reshape([(mod(i,2),i=1,16)],[8,2]));return
   end if
   call model%fit(csr_from_dense(data),[0,0,0,0,1,1,1,1]);response=model%decision_function(data)
 end subroutine
 subroutine smoke()
   type(multinomial_nb)::nb
   type(pipeline)::model
   type(maxabs_scaler)::scale
   type(bagging_classifier)::bag,copy
   real(dp)::data(8,2)
   real(dp),allocatable::logs(:,:)
   data=1;data(:,1)=[(real(i,dp),i=1,8)]
   bag%n_estimators=3;bag%warm_start=.true.;nb%alpha=.7_dp;allocate(bag%estimator,source=nb)
   call bag%fit(csr_from_dense(data),[0,0,0,0,1,1,1,1]);copy=bag;call reset_search_clone(copy)
   call require(.not.allocated(copy%estimators_).and.allocated(copy%estimator),'Bagging constructor clone')
   call require(allocated(bag%estimators_),'Bagging clone retains original fit')
   allocate(model%steps(2));model%steps(1)%name='scale';model%steps(2)%name='bag'
   allocate(model%steps(1)%model,source=scale);allocate(model%steps(2)%model,source=copy)
   call model%fit(csr_from_dense(data),[0,0,0,0,1,1,1,1]);logs=model%predict_log_proba(data)
   call require(maxval(abs(sum(exp(logs),dim=2)-1))<1.e-12_dp,'sparse Bagging Pipeline log response')
 end subroutine
 subroutine make_base(classifier,code,base)
  logical,intent(in)::classifier
  integer,intent(in)::code
  class(*),allocatable,intent(out)::base
  real(dp)::x(4,5),y(4)
  integer::i
  if(code<0)return
  if(classifier)then
   select case(code)
   case(0);allocate(decision_tree_classifier::base)
   case(1);allocate(extra_tree_classifier::base)
   case(2);allocate(adaboost_classifier::base)
   case(3);allocate(gradient_boosting_classifier::base)
   case(4);allocate(kneighbors_classifier::base)
   case(5);allocate(dummy_classifier::base)
   case(6);allocate(perceptron::base)
   case(7);allocate(multinomial_nb::base)
   end select
  else
   select case(code)
   case(0);allocate(decision_tree_regressor::base)
   case(1);allocate(extra_tree_regressor::base)
   case(2);allocate(adaboost_regressor::base)
   case(3);allocate(gradient_boosting_regressor::base)
   case(4);allocate(kneighbors_regressor::base)
   case(5);allocate(dummy_regressor::base)
   case(6);allocate(linear_regression::base)
   case(7);allocate(ridge::base)
   case(8);allocate(elastic_net::base)
   case(9);allocate(sgd_regressor::base)
   end select
  end if
  select type(base)
  class is(decision_tree_classifier);base%max_depth=2
  class is(decision_tree_regressor);base%max_depth=2
  type is(adaboost_classifier);base%n_estimators=3;base%max_depth=1;base%learning_rate=.7_dp
  type is(adaboost_regressor);base%n_estimators=3;base%max_depth=2;base%learning_rate=.7_dp
  type is(gradient_boosting_classifier);base%n_estimators=3;base%max_depth=2;base%learning_rate=.13_dp
  type is(gradient_boosting_regressor);base%n_estimators=3;base%max_depth=2;base%learning_rate=.13_dp
  type is(kneighbors_classifier);base%n_neighbors=1
  type is(kneighbors_regressor);base%n_neighbors=1
  type is(perceptron);base%max_iter=7;base%tol=-1;base%shuffle=.true.
  type is(multinomial_nb);base%alpha=.7_dp
  type is(ridge);base%alpha=.7_dp;base%solver='lsqr';base%tol=1.e-12_dp
  type is(elastic_net)
   base%alpha=.05_dp;base%l1_ratio=.3_dp;base%tol=1.e-10_dp;base%max_iter=10000;base%warm_start=.true.
   do i=1,4;x(i,:)=real(i,dp);y(i)=i*i;end do
   call base%fit(x,y)
  type is(sgd_regressor)
   base%max_iter=7;base%tol=-1;base%shuffle=.true.;base%learning_rate='constant';base%eta0=.03_dp;base%alpha=.001_dp;base%average=3
  end select
 end subroutine
end program
