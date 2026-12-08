program test_bagging_responses
 use sklearn_common,only:dp,require
 use sklearn_bagging,only:bagging_classifier,bagging_regressor
 use sklearn_tree,only:decision_tree_classifier,extra_tree_classifier
 use sklearn_adaboost,only:adaboost_classifier
 use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier
 use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier
 use sklearn_linear_model,only:logistic_regression,perceptron,passive_aggressive_classifier
 use sklearn_ridge_classification,only:ridge_classifier
 use sklearn_sgd,only:sgd_classifier
 use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb,categorical_nb,gaussian_nb
 use sklearn_neighbors,only:kneighbors_classifier
 use sklearn_neural_network,only:mlp_classifier
 use sklearn_svm,only:svc,nu_svc,linear_svc
 use sklearn_dummy,only:dummy_classifier,dummy_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_sparse_indexing,only:csr_columns
 use sklearn_csc,only:csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite,ieee_is_negative,ieee_value,ieee_quiet_nan
 implicit none
 type(bagging_classifier)::clf
 type(bagging_regressor)::reg
 class(*),allocatable::base
 type(csr_matrix)::train,query
 real(dp)::x(24,5),y(24),w(24),maximum=0
 real(dp),allocatable::q(:,:),a(:,:),data(:)
 integer,allocatable::ptr(:),idx(:)
 integer::labels(24),u,c,cases,code,storage,setting,seed,weighted,accepted,stages,decision_status, &
   stage,fit_count,query_count,nq,nstored,groups=0,nans=0,infinities=0,finite_logs=0
 character(512)::arg
 call get_command_argument(1,arg)
 if(trim(arg)=='memory')then
   call memory();stop
 end if
 if(len_trim(arg)==0)then
   call smoke();print *,'bagging responses native passed';stop
 end if
 if(trim(arg)=='unfitted'.or.trim(arg)=='width'.or.trim(arg)=='no_decision'.or.trim(arg)=='bad_count')then
   call guard(trim(arg));error stop 'bad response accepted'
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
   read(u,*)code,storage,setting,seed,weighted,accepted,stages,decision_status,nq
   if(allocated(q))deallocate(q)
   allocate(q(nq,5));read(u,*)x;read(u,*)labels;read(u,*)y;read(u,*)w;read(u,*)q
   read(u,*)nstored;allocate(ptr(25),idx(nstored),data(nstored));read(u,*)ptr;read(u,*)idx;read(u,*)data
   train=csr_from_arrays(24,5,ptr,idx,data);deallocate(ptr,idx,data);query=csr_from_dense(q)
   clf=bagging_classifier();reg=bagging_regressor();clf%random_state=seed;reg%random_state=seed
   select case(setting)
   case(1)
     clf%bootstrap_features=.true.;clf%max_features=5;clf%max_samples=16
   case(2)
     clf%bootstrap=.false.;clf%max_features=3;clf%max_samples=13
   case(3)
     clf%warm_start=.true.;clf%max_features=2;clf%max_samples=16
   case(4)
     clf%max_features=3;clf%max_samples=3
   end select
   call make_base(code,base)
   do stage=1,stages
     read(u,*)fit_count,query_count;clf%n_estimators=fit_count;reg%n_estimators=fit_count
     if(code==-1)then
       call reg%fit(x,y,base);reg%n_estimators=query_count
       call compare(reshape(reg%predict(q),[nq,1]),'reg dense count')
       call compare(reshape(reg%predict(query),[nq,1]),'reg CSR count')
       cycle
     end if
     select case(storage)
     case(3)
       if(weighted==0)then
         call clf%fit(x,labels,base)
       else
         call clf%fit(x,labels,base,w)
       end if
     case(1)
       if(weighted==0)then
         call clf%fit(csc_from_csr(train),labels,base)
       else
         call clf%fit(csc_from_csr(train),labels,base,w)
       end if
     case default
       if(weighted==0)then
         call clf%fit(train,labels,base)
       else
         call clf%fit(train,labels,base,w)
       end if
     end select
     call require(accepted==1.or.stage<stages,'Source-rejected Bagging fit accepted')
     if(setting==7)call alter_members()
     clf%n_estimators=query_count
     call compare(clf%predict_proba(q),'dense probability')
     if(any(code==[8,11,18,19]).or.(storage==3.and.any(code==[16,17,21])))then
       call compare(clf%predict_proba(q),'dense-only probability adapter')
     else
       call compare(clf%predict_proba(query),'CSR probability')
     end if
     call compare(clf%predict_log_proba(q),'dense log probability')
     if(any(code==[8,11,18,19]).or.(storage==3.and.any(code==[16,17,21])))then
       call compare(clf%predict_log_proba(q),'dense-only log probability adapter')
     else
       call compare(clf%predict_log_proba(query),'CSR log probability')
     end if
     if(decision_status/=0)then
       a=clf%decision_function(q)
       call require(decision_status/=2,'Source-rejected decision accepted')
       call compare(a,'dense decision')
       if(any(code==[8,11,18,19]).or.(storage==3.and.any(code==[16,17,21])))then
         call compare(clf%decision_function(q),'dense-only decision adapter')
       else
         call compare(clf%decision_function(query),'CSR decision')
       end if
     end if
   end do
   if(allocated(base))deallocate(base)
 end do
 close(u)
 print *,'bagging responses Source passed',cases,groups,maximum,nans,infinities,finite_logs
contains
 subroutine alter_members()
   integer::b,i,target(24)
   do b=1,2
     target=0
     if(b==2)target=[(mod(mod(i-1,3),2),i=1,24)]
     select type(model=>clf%estimators_(b)%estimator)
     type is(adaboost_classifier)
       if(storage==3)then
         call model%fit(x(:,clf%estimators_features_(b)%values),target)
       else
         call model%fit(csr_columns(train,clf%estimators_features_(b)%values),target)
       end if
     end select
   end do
 end subroutine
 subroutine compare(actual,name)
   real(dp),intent(in)::actual(:,:)
   character(*),intent(in)::name
   real(dp),allocatable::expected(:,:)
   real(dp)::error
   integer::nr,nc,i,j
   read(u,*)nr,nc;allocate(expected(nr,nc));read(u,*)expected
   call require(all(shape(actual)==[nr,nc]),name//': shape')
   do j=1,nc
     do i=1,nr
       if(ieee_is_nan(expected(i,j)))then
         call require(ieee_is_nan(actual(i,j)),name//': NaN');nans=nans+1;cycle
       end if
       call require(.not.ieee_is_nan(actual(i,j)),name//': unexpected NaN')
       call require(ieee_is_finite(actual(i,j)).eqv.ieee_is_finite(expected(i,j)),name//': finite class')
       if(.not.ieee_is_finite(expected(i,j)))then
         call require(ieee_is_negative(actual(i,j)).eqv.ieee_is_negative(expected(i,j)),name//': infinity sign')
         infinities=infinities+1;cycle
       end if
       error=abs(actual(i,j)-expected(i,j))/(1+abs(expected(i,j)));maximum=max(maximum,error)
       if(error>3.e-8_dp)then
         print *,c,stage,code,storage,setting,seed,weighted,name,i,j,actual(i,j),expected(i,j),error
         error stop 'bagging response mismatch'
       end if
       if(index(name,'log probability')>0.and.expected(i,j)<-745)finite_logs=finite_logs+1
     end do
   end do
   groups=groups+1
 end subroutine
 subroutine make_base(code,base)
   integer,intent(in)::code
   class(*),allocatable,intent(out)::base
   select case(code)
   case(-1);allocate(dummy_regressor::base)
   case(0);allocate(decision_tree_classifier::base)
   case(1);allocate(extra_tree_classifier::base)
   case(2);allocate(adaboost_classifier::base)
   case(3);allocate(gradient_boosting_classifier::base)
   case(4);allocate(kneighbors_classifier::base)
   case(5);allocate(dummy_classifier::base)
   case(6);allocate(perceptron::base)
   case(7);allocate(multinomial_nb::base)
   case(8);allocate(gaussian_nb::base)
   case(9);allocate(bernoulli_nb::base)
   case(10);allocate(complement_nb::base)
   case(11);allocate(categorical_nb::base)
   case(12);allocate(logistic_regression::base)
   case(13,14,22);allocate(sgd_classifier::base)
   case(15);allocate(linear_svc::base)
   case(16,21);allocate(svc::base)
   case(17);allocate(nu_svc::base)
   case(18);allocate(hist_gradient_boosting_classifier::base)
   case(19);allocate(ridge_classifier::base)
   case(20);allocate(mlp_classifier::base)
   case(23);allocate(passive_aggressive_classifier::base)
   end select
   select type(base)
   class is(decision_tree_classifier);base%max_depth=2
   type is(adaboost_classifier);base%n_estimators=3;base%max_depth=1;base%learning_rate=.7_dp
   type is(gradient_boosting_classifier);base%n_estimators=3;base%max_depth=2;base%learning_rate=.13_dp
   type is(kneighbors_classifier);base%n_neighbors=1
   type is(perceptron);base%max_iter=7;base%tol=-1;base%shuffle=.true.
   class is(multinomial_nb);base%alpha=.7_dp
   type is(categorical_nb);base%alpha=.7_dp
   type is(gaussian_nb)
     if(setting==5)base%var_smoothing=0
   class is(logistic_regression);base%c=.7_dp;base%solver='newton-cg';base%tol=1.e-10_dp;base%max_iter=500
   type is(sgd_classifier)
     base%loss='log_loss';if(code==14)base%loss='modified_huber'
     if(code==22)base%loss='hinge'
     base%max_iter=7;base%tol=-1;base%shuffle=.true.;base%learning_rate='constant';base%eta0=.03_dp;base%alpha=.001_dp
   type is(linear_svc);base%dual='false';base%tol=1.e-9_dp;base%max_iter=10000
   type is(svc);base%probability=code/=21;base%tol=1.e-3_dp
   type is(nu_svc);base%probability=.true.;base%nu=.3_dp
   type is(hist_gradient_boosting_classifier)
     base%max_iter=3;base%max_depth=2;base%min_samples_leaf=3;base%max_bins=16;base%early_stopping=.false.
   class is(ridge_classifier);base%alpha=.7_dp
   type is(mlp_classifier);base%hidden_layer_sizes=[3];base%max_iter=7;base%tol=0;base%solver='adam'
   type is(passive_aggressive_classifier);base%max_iter=7;base%tol=-1;base%shuffle=.true.
   end select
 end subroutine
 subroutine smoke()
   real(dp)::x(6,2)
   integer::i
   do i=1,6;x(i,:)=[real(i,dp),real(mod(i,2),dp)];end do
   clf%n_estimators=3;call clf%fit(x,[0,0,0,1,1,1]);a=clf%predict_log_proba(csr_from_dense(x))
   call require(all(abs(sum(exp(a),dim=2)-1)<1.e-14_dp),'tree ensemble log probabilities')
   setting=0;call make_base(6,base);call clf%fit(csr_from_dense(x),[0,0,0,1,1,1],base)
   a=clf%decision_function(x);call require(all(shape(a)==[6,1]),'binary decision column adapter')
 end subroutine
 subroutine memory()
   type(csr_matrix)::wide
   type(dummy_classifier)::dummy
   type(perceptron)::linear
   integer,parameter::n=1000,p=20000
   integer::i,target(n)
   wide%n_rows=n;wide%n_cols=p;allocate(wide%indptr(n+1),wide%indices(2*n),wide%data(2*n))
   do i=1,n
     wide%indptr(i)=2*i-1;wide%indices(2*i-1:2*i)=[1,p]
     wide%data(2*i-1:2*i)=[real(mod(i,17),dp),real(mod(i,23),dp)];target(i)=mod(i,2)
   end do
   wide%indptr(n+1)=2*n+1;clf%n_estimators=4;clf%max_features=2;clf%max_samples=500
   call clf%fit(wide,target,dummy);a=clf%predict_log_proba(wide)
   call require(all(ieee_is_finite(a)),'wide bagging log probabilities')
   linear%max_iter=7;linear%tol=-1;call clf%fit(wide,target,linear);a=clf%decision_function(wide)
   call require(all(ieee_is_finite(a)).and.all(shape(a)==[n,1]),'wide bagging decisions')
   print *,'wide bagging responses memory passed',clf%n_estimators_
 end subroutine
 subroutine guard(mode)
   character(*),intent(in)::mode
   real(dp)::x(6,2)
   x=1;clf%n_estimators=3
   if(mode/='unfitted')call clf%fit(x,[0,0,0,1,1,1])
   select case(mode)
   case('unfitted');a=clf%predict_log_proba(csr_from_dense(x))
   case('width');a=clf%predict_log_proba(x(:,:1))
   case('no_decision');a=clf%decision_function(csr_from_dense(x))
   case('bad_count');clf%n_estimators=0;a=clf%predict_log_proba(x)
   end select
 end subroutine
end program
