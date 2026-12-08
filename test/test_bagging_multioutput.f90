program test_bagging_multioutput
 use sklearn_common,only:dp,require
 use sklearn_multioutput,only:multi_output_regressor,multi_output_classifier,regressor_chain,classifier_chain,multioutput_probability
 use sklearn_bagging,only:bagging_classifier,bagging_regressor
 use sklearn_tree,only:decision_tree_classifier,decision_tree_regressor
 use sklearn_linear_model,only:ridge,elastic_net,perceptron
 use sklearn_naive_bayes,only:multinomial_nb
 use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor
 use sklearn_dummy,only:dummy_classifier,dummy_regressor
 use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier,gradient_boosting_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite,ieee_is_negative
 implicit none
 type(multi_output_regressor)::mr
 type(multi_output_classifier)::mc
 type(regressor_chain)::rc
 type(classifier_chain)::cc
 type(bagging_regressor)::reg
 type(bagging_classifier)::clf
 type(multioutput_probability),allocatable::prob(:)
 type(csr_matrix)::train,query
 real(dp)::x(24,4),y(24,3),w(24),q(7,4),maximum=0
 integer::labels(24,3),kind,code,storage,weighted,seed,sampling,prefit,ordering,cv,method,accepted,has_decision, &
   cases,c,u,j,i,groups=0,nans=0,infinities=0
 real(dp),allocatable::a(:,:)
 class(*),allocatable::leaf
 character(512)::arg
 character(20)::selected
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
   call smoke();print *,'bagging multioutput native passed';stop
 end if
 if(trim(arg)=='memory')then
   call memory();stop
 end if
 if(trim(arg)=='partial_reg'.or.trim(arg)=='partial_clf'.or.trim(arg)=='unavailable_decision')then
   call guard(trim(arg));error stop 'unsupported Bagging wrapper operation accepted'
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
   read(u,*)kind,code,storage,weighted,seed,sampling,prefit,ordering,cv,method,accepted,has_decision
   read(u,*)x;read(u,*)y;read(u,*)labels;read(u,*)w;read(u,*)q
   train=csr_from_dense(x);query=csr_from_dense(q)
   mr=multi_output_regressor();mc=multi_output_classifier();rc=regressor_chain();cc=classifier_chain()
   reg=bagging_regressor();clf=bagging_classifier();call make_leaf()
   allocate(reg%estimator,source=leaf);allocate(clf%estimator,source=leaf)
   reg%n_estimators=4;clf%n_estimators=4;reg%random_state=seed;clf%random_state=seed
   reg%warm_start=prefit==1;clf%warm_start=prefit==1
   if(sampling==0)then
     reg%max_samples_fraction=.6_dp;clf%max_samples_fraction=.6_dp
     reg%max_features_fraction=.75_dp;clf%max_features_fraction=.75_dp
   else
     reg%max_samples=13;clf%max_samples=13;reg%max_features=4;clf%max_features=4
     reg%bootstrap_features=.true.;clf%bootstrap_features=.true.
   end if
   if(prefit==1)then
     reg%n_estimators=2;clf%n_estimators=2
     if(mod(kind,2)==1)then
       call reg%fit(2*x,y(:,1)+50)
     else
       call clf%fit(2*x,cshift(labels(:,1),1))
     end if
     reg%n_estimators=4;clf%n_estimators=4
   end if
   rc%cv=cv;cc%cv=cv;rc%random_state=17;cc%random_state=17
   if(ordering==1)then
     rc%order=[3,1,2];cc%order=[3,1,2]
   else if(ordering==2)then
     rc%random_order=.true.;cc%random_order=.true.
   end if
   select case(method)
   case(0);cc%chain_method='predict'
   case(1);cc%chain_method='predict_proba'
   case(2);cc%chain_method='predict_log_proba'
   case(3);cc%chain_method='decision_function'
   case(4);cc%chain_methods=[character(20)::'decision_function','predict_log_proba','predict_proba','predict']
   end select
   if(weighted==1)then
     call fit(w)
   else
     call fit()
   end if
   call require(accepted/=0,'Source-rejected Bagging wrapper fit accepted')
   select case(kind)
   case(1)
     a=mr%predict(q);call check(reshape(a,[size(a)]),'dense independent regression')
     a=mr%predict(query);call check(reshape(a,[size(a)]),'CSR independent regression')
     call check([mr%score(q,y(:7,:),w(:7)),mr%score(query,y(:7,:),w(:7))],'independent regression score')
     do j=1,3;call inspect(mr%estimators_(j)%estimator_);end do
   case(2)
     call check(real(reshape(mc%predict(q),[21]),dp),'dense independent labels',.true.)
     call check(real(reshape(mc%predict(query),[21]),dp),'CSR independent labels',.true.)
     prob=mc%predict_proba(q)
     do j=1,3
       call check(real(prob(j)%classes,dp),'classes',.true.);call check(reshape(prob(j)%values,[size(prob(j)%values)]),'dense probabilities')
     end do
     prob=mc%predict_proba(query)
     do j=1,3;call check(reshape(prob(j)%values,[size(prob(j)%values)]),'CSR probabilities');end do
     call check([mc%score(q,labels(:7,:)),mc%score(query,labels(:7,:))],'independent classification score')
     do j=1,3;call inspect(mc%estimators_(j)%estimator_);end do
   case(3)
     a=rc%predict(q);call check(reshape(a,[size(a)]),'dense regression chain')
     a=rc%predict(query);call check(reshape(a,[size(a)]),'CSR regression chain')
     call check([rc%score(q,y(:7,:),w(:7)),rc%score(query,y(:7,:),w(:7))],'regression chain score')
     call check(real(rc%order_,dp),'regression order',.true.)
     do j=1,3;call inspect(rc%estimators_(j)%estimator_);end do
   case(4)
     call check(real(reshape(cc%predict(q),[21]),dp),'dense chain labels',.true.)
     call check(real(reshape(cc%predict(query),[21]),dp),'CSR chain labels',.true.)
     a=cc%predict_proba(q);call check(reshape(a,[size(a)]),'dense chain probabilities')
     a=cc%predict_proba(query);call check(reshape(a,[size(a)]),'CSR chain probabilities')
     if(has_decision==1)then
       a=cc%decision_function(q);call check(reshape(a,[size(a)]),'dense chain decisions')
       a=cc%decision_function(query);call check(reshape(a,[size(a)]),'CSR chain decisions')
     end if
     call check([cc%score(q,labels(:7,:),w(:7)),cc%score(query,labels(:7,:),w(:7))],'classification chain score')
     call check(real(cc%order_,dp),'classification order',.true.)
     read(u,*)selected;call require(trim(selected)==trim(cc%chain_method_),'selected chain response')
     do j=1,3;call inspect(cc%estimators_(j)%estimator_);end do
   end select
   call require(accepted==1,'Source-rejected Bagging wrapper query accepted')
 end do
 close(u)
 print *,'bagging multioutput Source passed',cases,groups,maximum,nans,infinities
contains
 subroutine fit(weights)
   real(dp),optional,intent(in)::weights(:)
   if(storage==0)then
     select case(kind)
     case(1);call mr%fit(x,y,reg,weights)
     case(2);call mc%fit(x,labels,clf,weights)
     case(3);call rc%fit(x,y,reg,weights)
     case(4);call cc%fit(x,labels,clf,weights)
     end select
   else
     select case(kind)
     case(1);call mr%fit(train,y,reg,weights)
     case(2);call mc%fit(train,labels,clf,weights)
     case(3);call rc%fit(train,y,reg,weights)
     case(4);call cc%fit(train,labels,clf,weights)
     end select
   end if
 end subroutine
 subroutine make_leaf()
   if(allocated(leaf))deallocate(leaf)
   if(mod(kind,2)==1)then
     select case(code)
     case(0);allocate(decision_tree_regressor::leaf)
     case(1);allocate(ridge::leaf)
     case(2);allocate(elastic_net::leaf)
     case(3);allocate(dummy_regressor::leaf)
     case(4);allocate(kneighbors_regressor::leaf)
     case(5);allocate(gradient_boosting_regressor::leaf)
     end select
   else
     select case(code)
     case(0);allocate(decision_tree_classifier::leaf)
     case(1);allocate(multinomial_nb::leaf)
     case(2);allocate(perceptron::leaf)
     case(3);allocate(dummy_classifier::leaf)
     case(4);allocate(kneighbors_classifier::leaf)
     case(5);allocate(gradient_boosting_classifier::leaf)
     end select
   end if
   select type(base=>leaf)
   type is(decision_tree_classifier);base%max_depth=2
   type is(decision_tree_regressor);base%max_depth=2
   type is(ridge);base%alpha=.7_dp;base%solver='lsqr';base%tol=1.e-12_dp
   type is(elastic_net);base%alpha=.03_dp;base%l1_ratio=.4_dp;base%max_iter=10000;base%tol=1.e-10_dp;base%warm_start=.true.
   type is(multinomial_nb);base%alpha=.7_dp
   type is(perceptron);base%max_iter=7;base%tol=-1
   type is(kneighbors_regressor);base%n_neighbors=1
   type is(kneighbors_classifier);base%n_neighbors=1
   type is(gradient_boosting_classifier);base%n_estimators=3;base%max_depth=2;base%learning_rate=.13_dp
   type is(gradient_boosting_regressor);base%n_estimators=3;base%max_depth=2;base%learning_rate=.13_dp
   end select
 end subroutine
 subroutine inspect(object)
   class(*),intent(in)::object
   integer::b
   select type(model=>object)
   type is(bagging_classifier)
     call check(real(model%classes_,dp),'head classes',.true.)
     call check(real([model%n_features_in_,model%n_estimators_],dp),'head metadata',.true.)
     call check(real(model%seeds_,dp),'member seeds',.true.)
     do b=1,size(model%estimators_)
       call check(real(model%estimators_features_(b)%values,dp),'member columns',.true.)
       call check(real(model%estimators_samples_(b)%values,dp),'member rows',.true.)
     end do
   type is(bagging_regressor)
     call check(real([model%n_features_in_,model%n_estimators_],dp),'head metadata',.true.)
     call check(real(model%seeds_,dp),'member seeds',.true.)
     do b=1,size(model%estimators_)
       call check(real(model%estimators_features_(b)%values,dp),'member columns',.true.)
       call check(real(model%estimators_samples_(b)%values,dp),'member rows',.true.)
     end do
   end select
 end subroutine
 subroutine check(actual,name,exact)
   real(dp),intent(in)::actual(:)
   character(*),intent(in)::name
   logical,optional,intent(in)::exact
   real(dp),allocatable::expected(:)
   real(dp)::error
   integer::n,k
   read(u,*)n;allocate(expected(n));read(u,*)expected;call require(size(actual)==n,name//': shape')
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
       if(exact.and.actual(k)/=expected(k))then
         print *,c,kind,code,storage,weighted,seed,sampling,prefit,ordering,cv,method,name,k,actual(k),expected(k)
         error stop 'exact Bagging wrapper metadata mismatch'
       end if
     end if
     error=abs(actual(k)-expected(k))/(1+abs(expected(k)));maximum=max(maximum,error)
     if(error>3.e-8_dp)then
       print *,c,kind,code,storage,weighted,seed,sampling,prefit,ordering,cv,method,name,k,actual(k),expected(k),error
       error stop 'Bagging multioutput mismatch'
     end if
   end do
   groups=groups+1
 end subroutine
 subroutine smoke()
   type(bagging_regressor)::bag
   type(dummy_regressor)::dummy
   real(dp)::features(8,2),target(8,2)
   features=1;target(:,1)=[(real(i,dp),i=1,8)];target(:,2)=2*target(:,1)
   bag%n_estimators=3;allocate(bag%estimator,source=dummy)
   call mr%fit(csr_from_dense(features),target,bag);a=mr%predict(features)
   call require(all(shape(a)==[8,2]).and.all(ieee_is_finite(a)),'sparse independent Bagging')
   rc%order=[2,1];call rc%fit(csr_from_dense(features),target,bag);a=rc%predict(features)
   call require(all(shape(a)==[8,2]),'sparse Bagging chain')
 end subroutine
 subroutine guard(mode)
   character(*),intent(in)::mode
   real(dp)::features(8,2),target(8,2)
   integer::observed(8,2)
   type(bagging_classifier)::bag
   features=1;target=1;observed=0;observed(5:,:)=1
   select case(mode)
   case('partial_reg');call mr%partial_fit(features,target,reg)
   case('partial_clf');call mc%partial_fit(features,observed,bag)
   case('unavailable_decision')
     cc%chain_method='decision_function';call cc%fit(features,observed,bag)
   end select
 end subroutine
 subroutine memory()
   integer,parameter::n=1000,p=20000
   type(csr_matrix)::wide
   type(bagging_regressor)::bag
   type(dummy_regressor)::dummy
   real(dp)::target(n,3)
   wide%n_rows=n;wide%n_cols=p;allocate(wide%indptr(n+1),wide%indices(2*n),wide%data(2*n))
   do i=1,n
     wide%indptr(i)=2*i-1;wide%indices(2*i-1:2*i)=[1,p];wide%data(2*i-1:2*i)=[real(mod(i,17),dp),real(mod(i,23),dp)]
     target(i,:)=[real(i,dp),real(mod(i,3),dp),real(mod(i,7),dp)]
   end do
   wide%indptr(n+1)=2*n+1;bag%n_estimators=4;bag%max_features=2;bag%max_samples=500;allocate(bag%estimator,source=dummy)
   call mr%fit(wide,target,bag);a=mr%predict(wide)
   call require(all(ieee_is_finite(a)).and.all(shape(a)==[n,3]),'wide independent Bagging')
   rc%order=[3,1,2];call rc%fit(wide,target,bag);a=rc%predict(wide)
   call require(all(ieee_is_finite(a)).and.all(shape(a)==[n,3]),'wide chained Bagging')
   print *,'wide bagging multioutput memory passed'
 end subroutine
end program
