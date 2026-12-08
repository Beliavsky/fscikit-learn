program test_sparse_adaboost
 use sklearn_common,only:dp,require
 use sklearn_adaboost,only:adaboost_classifier
 use sklearn_adaboost_regression,only:adaboost_regressor
 use sklearn_tree,only:decision_tree_classifier,decision_tree_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc,csc_from_csr
 use sklearn_pipeline,only:pipeline
 use sklearn_compose,only:transformed_target_regressor
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 type(adaboost_regressor)::reg
 type(adaboost_classifier)::clf
 type(csr_matrix)::train,query
 type(csc_matrix)::columns
 real(dp)::yr(24),q(9,5),w(24),maximum=0
 integer::yc(24),kind,seed,loss,criterion,splitter,weighted,control,storage,ncases,u,c,i,j,nstored,accepted,groups=0
 integer,allocatable::ptr(:),idx(:),labels(:,:)
 real(dp),allocatable::data(:),a(:,:),b(:,:,:),p(:),v(:)
 character(512)::arg
 call get_command_argument(1,arg)
 if(trim(arg)=='memory')then
  call memory();stop
 end if
 if(trim(arg)=='nan'.or.trim(arg)=='infinity'.or.trim(arg)=='overflow'.or.trim(arg)=='empty'.or. &
    trim(arg)=='width'.or.trim(arg)=='weights'.or.trim(arg)=='negative'.or.trim(arg)=='unfitted')then
  call guards(trim(arg));error stop 'invalid sparse AdaBoost input accepted'
 end if
 if(len_trim(arg)==0)then
  call smoke();print *,'sparse AdaBoost native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)ncases
 do c=1,ncases
  read(u,*)kind,seed,loss,criterion,splitter,weighted,control,storage,accepted
  read(u,*)yr;read(u,*)yc;read(u,*)w;read(u,*)q;read(u,*)nstored
  allocate(ptr(merge(6,25,storage==1.or.storage==3)),idx(nstored),data(nstored))
  read(u,*)ptr;read(u,*)idx;read(u,*)data
  if(storage==1.or.storage==3)then
   columns=csc_from_arrays(24,5,ptr,idx,data);train=csr_from_csc(columns)
  else
   train=csr_from_arrays(24,5,ptr,idx,data)
  end if
  deallocate(ptr,idx,data);query=csr_from_dense(q)
  reg=adaboost_regressor();clf=adaboost_classifier()
  reg%random_state=seed;clf%random_state=seed;reg%max_depth=2;clf%max_depth=2
  reg%n_estimators=6;clf%n_estimators=6;reg%tree_random_state=42;clf%tree_random_state=42
  reg%learning_rate=.7_dp;clf%learning_rate=.7_dp
  select case(loss)
  case(0);reg%loss='linear'
  case(1);reg%loss='square'
  case(2);reg%loss='exponential'
  end select
  if(kind==1)then
   select case(criterion)
   case(0);reg%criterion='squared_error'
   case(1);reg%criterion='friedman_mse'
   case(2);reg%criterion='absolute_error'
   case(3);reg%criterion='poisson'
   end select
  else
   select case(criterion)
   case(0);clf%criterion='gini'
   case(1);clf%criterion='entropy'
   case(2);clf%criterion='log_loss'
   end select
  end if
  if(splitter==1)then
   reg%splitter='random';clf%splitter='random'
  end if
  if(control==1)then
   call reg%set_min_samples_leaf(.08_dp);call clf%set_min_samples_leaf(.08_dp)
   call reg%set_min_samples_split(.2_dp);call clf%set_min_samples_split(.2_dp)
   call reg%set_max_features(.6_dp);call clf%set_max_features(.6_dp)
   reg%min_weight_fraction_leaf=.03_dp;clf%min_weight_fraction_leaf=.03_dp
  else if(control==2)then
   reg%max_leaf_nodes=3;clf%max_leaf_nodes=3;reg%ccp_alpha=.003_dp;clf%ccp_alpha=.003_dp
   reg%learning_rate=1.3_dp;clf%learning_rate=1.3_dp
   call reg%set_max_features('sqrt');call clf%set_max_features('sqrt')
  end if
  if(kind==1)then
   if(storage==1.or.storage==3)then
    if(weighted>0)then
     call reg%fit(columns,yr,w)
    else
     call reg%fit(columns,yr)
    end if
   else
    if(weighted>0)then
     call reg%fit(train,yr,w)
    else
     call reg%fit(train,yr)
    end if
   end if
   call require(accepted==1,'Source-rejected AdaBoost fit was accepted')
   call compare(real([reg%n_estimators_,reg%n_features_in_],dp),'reg metadata')
   call compare(reg%estimator_weights_,'reg estimator weights');call compare(reg%estimator_errors_,'reg estimator errors')
   call compare(reg%feature_importances_,'reg importance')
   p=reg%predict(query);call compare(p,'reg predict')
   call require(maxval(abs(p-reg%predict(q)))<1.e-10_dp,'reg dense/sparse query agreement')
   a=reg%staged_predict(query);call compare(reshape(a,[size(a)]),'reg staged')
   v=reg%staged_score(query,yr(:9),w(:9));call compare(v,'reg staged scores')
   call compare([reg%score(query,yr(:9),w(:9))],'reg score')
   do i=1,size(reg%estimators_);call regtree(reg%estimators_(i));end do
  else
   if(storage==1.or.storage==3)then
    if(weighted>0)then
     call clf%fit(columns,yc,w)
    else
     call clf%fit(columns,yc)
    end if
   else
    if(weighted>0)then
     call clf%fit(train,yc,w)
    else
     call clf%fit(train,yc)
    end if
   end if
   call require(accepted==1,'Source-rejected AdaBoost fit was accepted')
   call compare(real([clf%n_estimators_,clf%n_features_in_,clf%n_classes_],dp),'clf metadata')
   call compare(clf%estimator_weights_,'clf estimator weights');call compare(clf%estimator_errors_,'clf estimator errors')
   call compare(clf%feature_importances_,'clf importance')
   a=clf%decision_function(query);call compare(reshape(a,[size(a)]),'clf decision')
   call require(maxval(abs(a-clf%decision_function(q)))<1.e-10_dp,'clf dense/sparse query agreement')
   a=clf%predict_proba(query);call compare(reshape(a,[size(a)]),'clf probability')
   a=clf%predict_log_proba(query);call compare(reshape(a,[size(a)]),'clf log probability')
   call compare(real(clf%predict(query),dp),'clf labels')
   if(clf%n_classes_>1)then
    b=clf%staged_decision_function(query);call compare(reshape(b,[size(b)]),'clf staged decision')
    b=clf%staged_predict_proba(query);call compare(reshape(b,[size(b)]),'clf staged probability')
    labels=clf%staged_predict(query);call compare(real(reshape(labels,[size(labels)]),dp),'clf staged labels')
    v=clf%staged_score(query,yc(:9),w(:9));call compare(v,'clf staged score')
   else
    ! Retained native correction: pinned Source staged generators divide by
    ! n_classes-1 and raise ZeroDivisionError for this single-class case.
    b=clf%staged_decision_function(query);call require(all(b==0),'native single-class staged decision correction')
    b=clf%staged_predict_proba(query);call require(all(b==1),'native single-class staged probability correction')
    labels=clf%staged_predict(query);call require(all(labels==clf%classes_(1)),'native single-class staged labels correction')
    v=clf%staged_score(query,yc(:9),w(:9));call require(all(v==1),'native single-class staged score correction')
   end if
   call compare([clf%score(query,yc(:9),w(:9))],'clf score')
   do i=1,size(clf%estimators_);call clftree(clf%estimators_(i));end do
  end if
 end do
 call composition_reference()
 close(u)
 print *,'sparse AdaBoost Source passed',ncases,groups,maximum
contains
 subroutine compare(values,name)
  real(dp),intent(in)::values(:)
  character(*),intent(in)::name
  real(dp),allocatable::expected(:)
  real(dp)::error
  integer::n
  read(u,*)n;allocate(expected(n));read(u,*)expected
  if(n/=size(values))then
   print *,c,kind,loss,criterion,splitter,weighted,control,storage,name,n,size(values)
   error stop 'reference shape mismatch'
  end if
  call require(all(ieee_is_finite(values)).and.all(ieee_is_finite(expected)),'finite Source AdaBoost fixture')
  error=maxval(abs(values-expected));maximum=max(maximum,error);groups=groups+1
  if(any(abs(values-expected)>2.e-10_dp*(1+abs(expected))))then
   print *,c,kind,loss,criterion,splitter,weighted,control,storage,name,error
   print *,values;print *,expected
   error stop 'reference value mismatch'
  end if
 end subroutine
 subroutine regtree(model)
  type(decision_tree_regressor),intent(in)::model
  real(dp),allocatable::state(:,:)
  integer::j
  call compare(real([model%node_count_,model%get_depth(),model%random_state],dp),'reg tree metadata')
  allocate(state(model%node_count_,8))
  do j=1,model%node_count_
   state(j,:)=[real(model%nodes_(j)%left,dp),real(model%nodes_(j)%right,dp), &
    real(merge(model%nodes_(j)%feature,-1,model%nodes_(j)%left/=0),dp),model%nodes_(j)%threshold, &
    model%nodes_(j)%impurity,model%nodes_(j)%weighted_n_samples,real(model%nodes_(j)%n_samples,dp),model%nodes_(j)%value]
  end do
  call compare(reshape(state,[size(state)]),'reg tree state')
 end subroutine
 subroutine clftree(model)
  type(decision_tree_classifier),intent(in)::model
  real(dp),allocatable::state(:,:),values(:,:)
  integer::j
  call compare(real([model%node_count_,model%get_depth(),model%random_state],dp),'clf tree metadata')
  allocate(state(model%node_count_,7),values(model%node_count_,size(model%classes_)))
  do j=1,model%node_count_
   state(j,:)=[real(model%nodes_(j)%left,dp),real(model%nodes_(j)%right,dp), &
    real(merge(model%nodes_(j)%feature,-1,model%nodes_(j)%left/=0),dp),model%nodes_(j)%threshold, &
    model%nodes_(j)%impurity,model%nodes_(j)%weighted_n_samples,real(model%nodes_(j)%n_samples,dp)]
   values(j,:)=model%nodes_(j)%probability
  end do
  call compare(reshape(state,[size(state)]),'clf tree state');call compare(reshape(values,[size(values)]),'clf tree probabilities')
 end subroutine
 subroutine composition_reference()
  type(pipeline)::pipe
  type(transformed_target_regressor)::target
  type(adaboost_regressor)::r
  type(adaboost_classifier)::g
  real(dp)::x(24,5),y(24),w(24),q(9,5)
  integer::labels(24),count,j,seed
  real(dp),allocatable::values(:,:)
  read(u,*)count
  do j=1,count
   read(u,*)seed;read(u,*)x;read(u,*)y;read(u,*)labels;read(u,*)w;read(u,*)q
   train=csr_from_dense(x);query=csr_from_dense(q)
   r=adaboost_regressor();g=adaboost_classifier();r%n_estimators=4;g%n_estimators=4;r%max_depth=2;g%max_depth=2
   r%random_state=seed;g%random_state=seed
   if(allocated(pipe%steps))deallocate(pipe%steps)
   allocate(pipe%steps(1));pipe%steps(1)%name='boost';allocate(pipe%steps(1)%model,source=r)
   call pipe%fit(train,y,w);call compare(pipe%predict(query),'Source pipeline reg')
   deallocate(pipe%steps(1)%model);allocate(pipe%steps(1)%model,source=g)
   call pipe%fit(train,labels,w);call compare(real(pipe%predict_class(query),dp),'Source pipeline clf labels')
   values=pipe%predict_proba(query);call compare(reshape(values,[size(values)]),'Source pipeline probabilities')
   values=pipe%decision_function(query);call compare(reshape(values,[size(values)]),'Source pipeline decisions')
   if(allocated(target%regressor))deallocate(target%regressor)
   allocate(target%regressor,source=r);call target%fit(train,y,w);call compare(target%predict(query),'Source target regressor')
  end do
 end subroutine
 subroutine smoke()
  real(dp)::x(8,2),y(8),w(8)
  real(dp),allocatable::prediction(:),proba(:,:),stages(:,:),scores(:)
  integer::labels(8),j
  x(:,1)=[(real(j,dp),j=1,8)];x(:,2)=0;y=x(:,1)**2;labels=[0,0,0,0,1,1,1,1];w=1
  train=csr_from_dense(x);reg%n_estimators=4;clf%n_estimators=4
  call reg%fit(train,y,w);prediction=reg%predict(train);stages=reg%staged_predict(train)
  call require(all(prediction==stages(:,size(stages,2))),'sparse AdaBoost reg stages')
  call clf%fit(csc_from_csr(train),labels,w);proba=clf%predict_proba(train)
  call require(all(clf%predict(train)==labels).and.all(abs(sum(proba,dim=2)-1)<1.e-14_dp),'sparse AdaBoost classification')
  call clf%fit(train,0*labels+5);proba=clf%predict_proba(train);scores=clf%staged_score(train,0*labels+5)
  call require(all(proba==1).and.all(scores==1),'single-class sparse AdaBoost')
 end subroutine
 subroutine memory()
  integer,parameter::n=1000,p=20000
  type(csr_matrix)::wide
  real(dp)::y(n)
  real(dp),allocatable::pred(:)
  integer::i
  wide%n_rows=n;wide%n_cols=p;allocate(wide%indptr(n+1),wide%indices(2*n),wide%data(2*n))
  do i=1,n
   wide%indptr(i)=2*i-1;wide%indices(2*i-1:2*i)=[1,p]
   wide%data(2*i-1:2*i)=[real(mod(i,17),dp),real(mod(i,23),dp)];y(i)=mod(i,17)
  end do
  wide%indptr(n+1)=2*n+1;reg%n_estimators=3;reg%max_depth=2
  call reg%fit(wide,y);pred=reg%predict(wide)
  call require(all(ieee_is_finite(pred)),'wide sparse AdaBoost bootstrap training')
  print *,'wide sparse AdaBoost memory passed',reg%n_estimators_
 end subroutine
 subroutine guards(mode)
  character(*),intent(in)::mode
  real(dp)::x(4,2),y(4),weights(4)
  real(dp),allocatable::pred(:)
  x=1;y=[1._dp,2._dp,3._dp,4._dp];weights=1;train=csr_from_dense(x);reg%n_estimators=2
  select case(mode)
  case('nan');train%data(1)=ieee_value(0._dp,ieee_quiet_nan)
  case('infinity');train%data(1)=ieee_value(0._dp,ieee_positive_inf)
  case('overflow');train%data(1)=huge(1._dp)
  case('empty');train=csr_from_dense(x(:0,:))
  case('weights');weights(1)=ieee_value(0._dp,ieee_quiet_nan)
  case('negative');weights(1)=-1
  case('unfitted');pred=reg%predict(train);return
  case('width')
   call reg%fit(train,y);query=csr_from_dense(x(:,:1));pred=reg%predict(query);return
  end select
  call reg%fit(train,y,weights)
 end subroutine
end program
