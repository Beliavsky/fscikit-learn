program test_sparse_bagging
 use sklearn_common,only:dp,require
 use sklearn_bagging,only:bagging_classifier,bagging_regressor
 use sklearn_tree,only:decision_tree_classifier,decision_tree_regressor,extra_tree_classifier,extra_tree_regressor
 use sklearn_adaboost,only:adaboost_classifier
 use sklearn_adaboost_regression,only:adaboost_regressor
 use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier,gradient_boosting_regressor
 use sklearn_linear_model,only:linear_regression,ridge,elastic_net,perceptron
 use sklearn_sgd,only:sgd_regressor
 use sklearn_naive_bayes,only:multinomial_nb,gaussian_nb
 use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor
 use sklearn_dummy,only:dummy_classifier,dummy_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc,csc_from_csr
 use sklearn_sparse_indexing,only:csr_columns
 use sklearn_sparse_leaf_dispatch,only:sparse_regression,sparse_labels,sparse_probabilities
 use sklearn_base_dispatch,only:base_proba,base_classes
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite,ieee_is_negative,ieee_value,ieee_quiet_nan
 implicit none
 type(bagging_classifier)::clf
 type(bagging_regressor)::reg
 class(*),allocatable::base
 type(csr_matrix)::train,query,design
 type(csc_matrix)::columns
 real(dp)::x(24,5),yr(24),w(24),q(7,5),maximum=0
 integer::yc(24),u,ncases,c,kind,code,seed,nclasses,weighted,setting,storage,accepted,stages,stage,b,nstored,nf,nmodel,groups=0,nanpairs=0
 integer,allocatable::ptr(:),idx(:)
 real(dp),allocatable::data(:),a(:,:)
 character(512)::arg
 call get_command_argument(1,arg)
 if(trim(arg)=='memory')then
  call memory();stop
 end if
 if(trim(arg)=='empty'.or.trim(arg)=='width'.or.trim(arg)=='weights'.or.trim(arg)=='unfitted'.or. &
    trim(arg)=='oob_without_bootstrap'.or.trim(arg)=='warm_oob'.or.trim(arg)=='unsupported_sparse')then
  call guards(trim(arg));error stop 'invalid sparse bagging input accepted'
 end if
 if(len_trim(arg)==0)then
  call smoke();print *,'sparse bagging native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)ncases
 do c=1,ncases
  read(u,*)kind,code,seed,nclasses,weighted,setting,storage,accepted,stages
  read(u,*)x;read(u,*)yr;read(u,*)yc;read(u,*)w;read(u,*)q;read(u,*)nstored
  allocate(ptr(merge(6,25,storage==1)),idx(nstored),data(nstored));read(u,*)ptr;read(u,*)idx;read(u,*)data
  if(storage==1)then
   columns=csc_from_arrays(24,5,ptr,idx,data);train=csr_from_csc(columns)
  else
   train=csr_from_arrays(24,5,ptr,idx,data)
  end if
  deallocate(ptr,idx,data);query=csr_from_dense(q)
  reg=bagging_regressor();clf=bagging_classifier();reg%random_state=seed;clf%random_state=seed
  select case(setting)
  case(1)
   reg%max_samples=16;clf%max_samples=16;reg%max_features=5;clf%max_features=5
   reg%bootstrap_features=.true.;clf%bootstrap_features=.true.;reg%oob_score=.true.;clf%oob_score=.true.
  case(2)
   reg%bootstrap=.false.;clf%bootstrap=.false.;reg%max_samples=13;clf%max_samples=13
   reg%max_features_fraction=.6_dp;clf%max_features_fraction=.6_dp
  case(3)
   reg%warm_start=.true.;clf%warm_start=.true.;reg%max_features=2;clf%max_features=2
   reg%max_samples_fraction=.65_dp;clf%max_samples_fraction=.65_dp
  case(4)
   reg%max_samples=3;clf%max_samples=3;reg%max_features=3;clf%max_features=3
   reg%oob_score=.true.;clf%oob_score=.true.
  end select
  call make_base(kind==2,code,base)
  do stage=1,stages
   read(u,*)nmodel;reg%n_estimators=nmodel;clf%n_estimators=nmodel
   if(kind==1)then
    select case(storage)
    case(1)
     if(weighted==0)then
      call reg%fit(columns,yr,base)
     else
      call reg%fit(columns,yr,base,w)
     end if
    case(3)
     if(weighted==0)then
      call reg%fit(x,yr,base)
     else
      call reg%fit(x,yr,base,w)
     end if
    case default
     if(weighted==0)then
      call reg%fit(train,yr,base)
     else
      call reg%fit(train,yr,base,w)
     end if
    end select
    call require(accepted==1.or.stage<stages,'Source-rejected bagging fit was accepted')
    call compare(real([reg%n_estimators_,reg%n_features_in_,reg%max_samples_,reg%max_features_,0],dp),'reg metadata')
    call compare(real(reg%seeds_,dp),'reg stored seed history',.true.)
    call compare(reg%predict(query),'reg CSR prediction');call compare(reg%predict(q),'reg dense prediction')
    call compare(reg%predict(train),'reg training prediction');call compare([reg%score(query,yr(:7),w(:7))],'reg weighted score')
    if(reg%oob_score)then
     call compare([reg%oob_score_],'reg OOB score');call compare(reg%oob_prediction_,'reg OOB prediction')
    end if
    do b=1,nmodel
     call compare(real(reg%estimators_features_(b)%values,dp),'reg feature draws')
     call compare(real(reg%estimators_samples_(b)%values,dp),'reg sample history')
     design=csr_columns(query,reg%estimators_features_(b)%values)
     call compare(sparse_regression(reg%estimators_(b)%estimator,design),'reg member query')
     design=csr_columns(train,reg%estimators_features_(b)%values)
     call compare(sparse_regression(reg%estimators_(b)%estimator,design),'reg member training')
     call component_tree(reg%estimators_(b)%estimator)
    end do
   else
    select case(storage)
    case(1)
     if(weighted==0)then
      call clf%fit(columns,yc,base)
     else
      call clf%fit(columns,yc,base,w)
     end if
    case(3)
     if(weighted==0)then
      call clf%fit(x,yc,base)
     else
      call clf%fit(x,yc,base,w)
     end if
    case default
     if(weighted==0)then
      call clf%fit(train,yc,base)
     else
      call clf%fit(train,yc,base,w)
     end if
    end select
    call require(accepted==1.or.stage<stages,'Source-rejected bagging fit was accepted')
    call compare(real([clf%n_estimators_,clf%n_features_in_,clf%max_samples_,clf%max_features_,clf%n_classes_],dp),'clf metadata')
    call compare(real(clf%classes_,dp),'clf global classes');call compare(real(clf%seeds_,dp),'clf stored seed history',.true.)
    call compare(real(clf%predict(query),dp),'clf CSR prediction');call compare(real(clf%predict(q),dp),'clf dense prediction')
    a=clf%predict_proba(query);call compare(reshape(a,[size(a)]),'clf CSR probability')
    a=clf%predict_proba(q);call compare(reshape(a,[size(a)]),'clf dense probability')
    a=clf%predict_proba(train);call compare(reshape(a,[size(a)]),'clf training probability')
    call compare([clf%score(query,yc(:7),w(:7))],'clf weighted score')
    if(clf%oob_score)then
     call compare([clf%oob_score_],'clf OOB score');call compare(reshape(clf%oob_decision_function_,[size(clf%oob_decision_function_)]),'clf OOB decisions')
    end if
    do b=1,nmodel
     call compare(real(clf%estimators_features_(b)%values,dp),'clf feature draws')
     call compare(real(clf%estimators_samples_(b)%values,dp),'clf sample history')
     call compare(real(base_classes(clf%estimators_(b)%estimator),dp),'clf member classes')
     design=csr_columns(query,clf%estimators_features_(b)%values)
     if(base_proba(clf%estimators_(b)%estimator))then
      a=sparse_probabilities(clf%estimators_(b)%estimator,design);call compare(reshape(a,[size(a)]),'clf member query')
      design=csr_columns(train,clf%estimators_features_(b)%values)
      a=sparse_probabilities(clf%estimators_(b)%estimator,design);call compare(reshape(a,[size(a)]),'clf member training')
     else
      call compare(real(sparse_labels(clf%estimators_(b)%estimator,design),dp),'clf member query')
      design=csr_columns(train,clf%estimators_features_(b)%values)
      call compare(real(sparse_labels(clf%estimators_(b)%estimator,design),dp),'clf member training')
     end if
     call component_tree(clf%estimators_(b)%estimator)
    end do
   end if
  end do
 end do
 close(u);print *,'sparse bagging Source passed',ncases,groups,maximum,nanpairs
contains
 subroutine compare(actual,name,exact)
  real(dp),intent(in)::actual(:)
  character(*),intent(in)::name
  logical,optional,intent(in)::exact
  real(dp),allocatable::expected(:)
  real(dp)::error
  integer::n,j
  read(u,*)n;allocate(expected(n));read(u,*)expected
  call require(n==size(actual),name//': reference shape')
  do j=1,n
   if(ieee_is_nan(expected(j)))then
    call require(ieee_is_nan(actual(j)),name//': expected NaN');nanpairs=nanpairs+1;cycle
   end if
   call require(.not.ieee_is_nan(actual(j)),name//': unexpected NaN')
   call require(ieee_is_finite(actual(j)).eqv.ieee_is_finite(expected(j)),name//': finite class')
   if(.not.ieee_is_finite(expected(j)))then
    call require(ieee_is_negative(actual(j)).eqv.ieee_is_negative(expected(j)),name//': infinity sign');cycle
   end if
   if(present(exact))then
    if(exact)call require(actual(j)==expected(j),name//': exact integer')
   end if
   error=abs(actual(j)-expected(j));maximum=max(maximum,error)
   if(error>3.e-8_dp*(1+abs(expected(j))))then
    print *,c,stage,kind,code,seed,nclasses,weighted,setting,storage,name,j,actual(j),expected(j),error
    error stop 'bagging reference mismatch'
   end if
  end do
  groups=groups+1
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
 subroutine component_tree(model)
  class(*),intent(in)::model
  real(dp),allocatable::state(:,:),values(:,:)
  integer::j
  select type(model)
  class is(decision_tree_regressor)
   call compare(real([model%node_count_,model%get_depth(),model%random_state],dp),'reg tree metadata',.true.)
   allocate(state(model%node_count_,8))
   do j=1,model%node_count_
    state(j,:)=[real(model%nodes_(j)%left,dp),real(model%nodes_(j)%right,dp),real(merge(model%nodes_(j)%feature,-1,model%nodes_(j)%left/=0),dp), &
     model%nodes_(j)%threshold,model%nodes_(j)%impurity,model%nodes_(j)%weighted_n_samples,real(model%nodes_(j)%n_samples,dp),model%nodes_(j)%value]
   end do
   call compare(reshape(state,[size(state)]),'reg tree state')
  class is(decision_tree_classifier)
   call compare(real([model%node_count_,model%get_depth(),model%random_state],dp),'clf tree metadata',.true.)
   allocate(state(model%node_count_,7),values(model%node_count_,size(model%classes_)))
   do j=1,model%node_count_
    state(j,:)=[real(model%nodes_(j)%left,dp),real(model%nodes_(j)%right,dp),real(merge(model%nodes_(j)%feature,-1,model%nodes_(j)%left/=0),dp), &
     model%nodes_(j)%threshold,model%nodes_(j)%impurity,model%nodes_(j)%weighted_n_samples,real(model%nodes_(j)%n_samples,dp)]
    values(j,:)=model%nodes_(j)%probability
   end do
   call compare(reshape(state,[size(state)]),'clf tree state');call compare(reshape(values,[size(values)]),'clf tree probabilities')
  end select
 end subroutine
 subroutine smoke()
  real(dp)::x(8,2),y(8),w(8)
  integer::labels(8),i
  real(dp),allocatable::prediction(:),a(:,:)
  do i=1,8;x(i,:)=[real(i,dp),real(mod(i,3),dp)];end do
  y=x(:,1)**2;labels=merge(0,1,x(:,1)<5);w=1;train=csr_from_dense(x)
  reg%n_estimators=4;reg%oob_score=.true.;call reg%fit(train,y,sample_weight=w);prediction=reg%predict(train)
  call require(all(ieee_is_finite(prediction)),'sparse bagging regression')
  clf%n_estimators=4;clf%oob_score=.true.;call clf%fit(csc_from_csr(train),labels,sample_weight=w)
  a=clf%predict_proba(train);call require(all(abs(sum(a,dim=2)-1)<1.e-14_dp),'sparse bagging probabilities')
 end subroutine
 subroutine memory()
  integer,parameter::n=1000,p=20000
  type(csr_matrix)::wide
  type(dummy_regressor)::dummy
  real(dp)::target(n)
  real(dp),allocatable::pred(:)
  integer::i
  wide%n_rows=n;wide%n_cols=p;allocate(wide%indptr(n+1),wide%indices(2*n),wide%data(2*n))
  do i=1,n
   wide%indptr(i)=2*i-1;wide%indices(2*i-1:2*i)=[1,p];wide%data(2*i-1:2*i)=[real(mod(i,17),dp),real(mod(i,23),dp)];target(i)=i
  end do
  wide%indptr(n+1)=2*n+1;reg%n_estimators=4;reg%max_features=2;reg%max_samples=500;reg%oob_score=.true.
  call reg%fit(wide,target,dummy);pred=reg%predict(wide)
  call require(all(ieee_is_finite(pred)).and.all(ieee_is_finite(reg%oob_prediction_)),'wide sparse bagging sampling and OOB')
  print *,'wide sparse bagging memory passed',reg%n_estimators_
 end subroutine
 subroutine guards(mode)
  character(*),intent(in)::mode
  real(dp)::x(4,2),target(4),w(4)
  real(dp),allocatable::p(:)
  type(gaussian_nb)::nb
  x=1;target=[1._dp,2._dp,3._dp,4._dp];w=1;train=csr_from_dense(x)
  select case(mode)
  case('unfitted');p=reg%predict(train);return
  case('empty');train=csr_from_dense(x(:0,:))
  case('width');call reg%fit(train,target);query=csr_from_dense(x(:,:1));p=reg%predict(query);return
  case('weights');w(1)=ieee_value(0._dp,ieee_quiet_nan)
  case('oob_without_bootstrap');reg%oob_score=.true.;reg%bootstrap=.false.
  case('warm_oob');reg%warm_start=.true.;reg%oob_score=.true.
  case('unsupported_sparse');call clf%fit(train,[0,0,1,1],nb);return
  end select
  call reg%fit(train,target,sample_weight=w)
 end subroutine
end program
