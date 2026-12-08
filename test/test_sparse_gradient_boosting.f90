program test_sparse_gradient_boosting
 use sklearn_common,only:dp,require
 use sklearn_classic_gradient_boosting,only:gradient_boosting_regressor,gradient_boosting_classifier
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc,csc_from_csr
 use sklearn_pipeline,only:pipeline
 use sklearn_multioutput,only:multi_output_regressor,multi_output_classifier,regressor_chain,classifier_chain,multioutput_probability
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_multiclass,only:one_vs_rest_classifier,one_vs_one_classifier,output_code_classifier
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 type(gradient_boosting_regressor)::reg
 type(gradient_boosting_classifier)::clf
 type(csr_matrix)::train,query
 type(csc_matrix)::columns
 real(dp)::yr(24),q(9,5),w(24),maximum=0
 integer::yc(24),kind,seed,loss,weighted,setting,storage,ncases,u,c,i,j,k,stage,stages,nstored,groups=0
 integer,allocatable::ptr(:),idx(:),leaves(:,:),cleaves(:,:,:)
 real(dp),allocatable::data(:),a(:,:),b(:,:,:),p(:),v(:,:)
 character(512)::arg
 call get_command_argument(1,arg)
 if(trim(arg)=='memory')then
  call memory();stop
 end if
 if(trim(arg)=='nan'.or.trim(arg)=='infinity'.or.trim(arg)=='overflow'.or.trim(arg)=='empty'.or. &
    trim(arg)=='width'.or.trim(arg)=='weights'.or.trim(arg)=='unfitted')then
  call guards(trim(arg));error stop 'invalid sparse gradient boosting input accepted'
 end if
 if(len_trim(arg)==0)then
  call smoke();print *,'sparse gradient boosting native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)ncases
 do c=1,ncases
  read(u,*)kind,seed,loss,weighted,setting,storage,stages
  read(u,*)yr;read(u,*)yc;read(u,*)w;read(u,*)q;read(u,*)nstored
  allocate(ptr(merge(6,25,storage==1.or.storage==3)),idx(nstored),data(nstored))
  read(u,*)ptr;read(u,*)idx;read(u,*)data
  if(storage==1.or.storage==3)then
   columns=csc_from_arrays(24,5,ptr,idx,data);train=csr_from_csc(columns)
  else
   train=csr_from_arrays(24,5,ptr,idx,data)
  end if
  deallocate(ptr,idx,data)
  query=csr_from_dense(q)
  reg=gradient_boosting_regressor();clf=gradient_boosting_classifier()
  reg%random_state=seed;clf%random_state=seed;reg%max_depth=2;clf%max_depth=2
  reg%learning_rate=.13_dp;clf%learning_rate=.13_dp
  select case(loss)
  case(0);reg%loss='squared_error'
  case(1);reg%loss='absolute_error'
  case(2);reg%loss='quantile'
  case(3);reg%loss='huber'
  case(4);clf%loss='log_loss'
  case(5);clf%loss='exponential'
  end select
  if(setting==1)then
   reg%subsample=.7_dp;clf%subsample=.7_dp
   reg%ccp_alpha=.003_dp;clf%ccp_alpha=.003_dp
   call reg%set_max_features('sqrt');call clf%set_max_features('sqrt')
   call reg%set_min_samples_leaf(.08_dp);call clf%set_min_samples_leaf(.08_dp)
   reg%max_leaf_nodes=4;clf%max_leaf_nodes=4
  end if
  if(setting==2.or.setting==4)then
   reg%n_iter_no_change=2;clf%n_iter_no_change=2
   reg%validation_fraction=.25_dp;clf%validation_fraction=.25_dp
   reg%tol=.02_dp;clf%tol=.02_dp
  end if
  if(setting==2)then
   reg%init_zero=.true.;clf%init_zero=.true.;reg%criterion='squared_error';clf%criterion='squared_error';reg%alpha=.7_dp
  end if
  if(setting>=3)then
   reg%warm_start=.true.;clf%warm_start=.true.;reg%subsample=.7_dp;clf%subsample=.7_dp
  end if
  do stage=1,stages
   read(u,*)i;reg%n_estimators=i;clf%n_estimators=i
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
    call compare(real([reg%n_estimators_,reg%n_features_in_,reg%max_features_],dp),'reg metadata')
    call compare([reg%init_],'reg init')
    call compare(reg%train_score_,'reg train loss')
    call compare(reg%feature_importances_,'reg importance')
    if(allocated(reg%oob_scores_))then
     call compare(reg%oob_scores_,'reg OOB loss');call compare(reg%oob_improvement_,'reg OOB improvement')
     call compare([reg%oob_score_],'reg OOB score')
    end if
    p=reg%predict(query);call compare(p,'reg predict')
    call require(maxval(abs(p-reg%predict(q)))<1.e-10_dp,'reg dense/sparse query agreement')
    a=reg%staged_predict(query);call compare(reshape(a,[size(a)]),'reg staged')
    leaves=reg%apply(query);call compare(real(reshape(leaves,[size(leaves)]),dp),'reg apply')
    do i=1,size(reg%estimators_);call tree(reg%estimators_(i));end do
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
    call compare(real([clf%n_estimators_,clf%n_features_in_,clf%max_features_],dp),'clf metadata')
    call compare(clf%init_,'clf init');call compare(clf%train_score_,'clf train loss')
    call compare(clf%feature_importances_,'clf importance')
    if(allocated(clf%oob_scores_))then
     call compare(clf%oob_scores_,'clf OOB loss');call compare(clf%oob_improvement_,'clf OOB improvement')
     call compare([clf%oob_score_],'clf OOB score')
    end if
    a=clf%decision_function(query);call compare(reshape(a,[size(a)]),'clf decision')
    call require(maxval(abs(a-clf%decision_function(q)))<1.e-10_dp,'clf dense/sparse query agreement')
    a=clf%predict_proba(query);call compare(reshape(a,[size(a)]),'clf probability')
    a=clf%predict_log_proba(query);call compare(reshape(a,[size(a)]),'clf log probability')
    call compare(real(clf%predict(query),dp),'clf labels')
    b=clf%staged_decision_function(query);call compare(reshape(b,[size(b)]),'clf staged decision')
    b=clf%staged_predict_proba(query);call compare(reshape(b,[size(b)]),'clf staged probability')
    leaves=clf%staged_predict(query);call compare(real(reshape(leaves,[size(leaves)]),dp),'clf staged labels')
    cleaves=clf%apply(query);call compare(real(reshape(cleaves,[size(cleaves)]),dp),'clf apply')
    do k=1,clf%n_trees_per_iteration_
     do i=1,size(clf%estimators_,1);call tree(clf%estimators_(i,k));end do
    end do
   end if
  end do
 end do
 call composition_reference()
 close(u)
 print *,'sparse gradient boosting Source passed',ncases,groups,maximum
contains
 subroutine composition_reference()
  type(pipeline)::pipe
  type(transformed_target_regressor)::target
  type(multi_output_regressor)::mr
  type(multi_output_classifier)::mc
  type(regressor_chain)::rc
  type(classifier_chain)::cc
  type(one_vs_rest_classifier)::ovr
  type(one_vs_one_classifier)::ovo
  type(output_code_classifier)::code
  type(gradient_boosting_regressor)::r
  type(gradient_boosting_classifier)::g
  type(multioutput_probability),allocatable::prob(:)
  real(dp)::x(24,5),y(24,2),w(24),q(9,5)
  integer::labels(24,2),chain_targets(24,2),count,j,k,seed
  real(dp),allocatable::values(:,:)
  integer,allocatable::many(:,:)
  character(20),parameter::methods(4)=[character(20)::'predict','predict_proba','predict_log_proba','decision_function']
  read(u,*)count
  do j=1,count
   read(u,*)seed;read(u,*)x;read(u,*)y;read(u,*)labels;read(u,*)w;read(u,*)q
   train=csr_from_dense(x);query=csr_from_dense(q)
   r=gradient_boosting_regressor();g=gradient_boosting_classifier()
   r%n_estimators=4;g%n_estimators=4;r%max_depth=2;g%max_depth=2
   r%random_state=seed;g%random_state=seed;r%subsample=.7_dp;g%subsample=.7_dp
   if(allocated(pipe%steps))deallocate(pipe%steps)
   allocate(pipe%steps(1));pipe%steps(1)%name='boost';allocate(pipe%steps(1)%model,source=r)
   call pipe%fit(train,y(:,1),w);call compare(pipe%predict(query),'Source pipeline reg')
   deallocate(pipe%steps(1)%model);allocate(pipe%steps(1)%model,source=g)
   call pipe%fit(train,labels(:,1),w);call compare(real(pipe%predict_class(query),dp),'Source pipeline clf labels')
   values=pipe%predict_proba(query);call compare(reshape(values,[size(values)]),'Source pipeline probabilities')
   values=pipe%decision_function(query);call compare(reshape(values,[size(values)]),'Source pipeline decisions')
   if(allocated(target%regressor))deallocate(target%regressor)
   allocate(target%regressor,source=r);call target%fit(train,y(:,1),w)
   call compare(target%predict(query),'Source target regressor')
   call mr%fit(train,y,r,w);values=mr%predict(query);call compare(reshape(values,[size(values)]),'Source independent reg')
   call mc%fit(train,labels,g,w);many=mc%predict(query);call compare(real(reshape(many,[size(many)]),dp),'Source independent clf')
   prob=mc%predict_proba(query)
   do k=1,size(prob);call compare(reshape(prob(k)%values,[size(prob(k)%values)]),'Source independent probabilities');end do
   rc%order=[2,1];call rc%fit(train,y,r,w);values=rc%predict(query)
   call compare(reshape(values,[size(values)]),'Source regression chain')
   chain_targets(:,1)=merge(1,0,labels(:,1)>-7);chain_targets(:,2)=labels(:,2)
   do k=1,4
    cc%order=[2,1];cc%chain_method=methods(k);call cc%fit(train,chain_targets,g,w)
    many=cc%predict(query);call compare(real(reshape(many,[size(many)]),dp),'Source classifier chain labels')
    values=cc%predict_proba(query);call compare(reshape(values,[size(values)]),'Source classifier chain probability')
    values=cc%decision_function(query);call compare(reshape(values,[size(values)]),'Source classifier chain decision')
   end do
   call ovr%fit(train,labels(:,1),g);call compare(real(ovr%predict(query),dp),'Source OVR labels')
   values=ovr%predict_proba(query);call compare(reshape(values,[size(values)]),'Source OVR probabilities')
   values=ovr%decision_function(query);call compare(reshape(values,[size(values)]),'Source OVR decisions')
   call ovo%fit(train,labels(:,1),g);call compare(real(ovo%predict(query),dp),'Source OVO labels')
   values=ovo%decision_function(query);call compare(reshape(values,[size(values)]),'Source OVO decisions')
   code%random_state=seed;call code%fit(train,labels(:,1),g);call compare(real(code%predict(query),dp),'Source output-code labels')
  end do
 end subroutine
 subroutine compare(values,name)
  real(dp),intent(in)::values(:)
  character(*),intent(in)::name
  real(dp),allocatable::expected(:)
  real(dp)::error
  integer::n
  read(u,*)n;allocate(expected(n));read(u,*)expected
  if(n/=size(values))then
   print *,c,stage,kind,loss,weighted,setting,storage,name,n,size(values)
   error stop 'reference shape mismatch'
  end if
  call require(all(ieee_is_finite(values)).and.all(ieee_is_finite(expected)),'finite Source boosting fixture')
  error=maxval(abs(values-expected));maximum=max(maximum,error);groups=groups+1
  if(any(abs(values-expected)>2.e-10_dp*(1+abs(expected))))then
   print *,c,stage,kind,loss,weighted,setting,storage,name,error
   print *,values;print *,expected
   error stop 'reference value mismatch'
  end if
 end subroutine
 subroutine tree(model)
  type(decision_tree_regressor),intent(in)::model
  real(dp),allocatable::state(:,:)
  integer::j
  call compare(real([model%node_count_,model%get_depth()],dp),'tree metadata')
  allocate(state(model%node_count_,8))
  do j=1,model%node_count_
   state(j,:)=[real(model%nodes_(j)%left,dp),real(model%nodes_(j)%right,dp), &
    real(merge(model%nodes_(j)%feature,-1,model%nodes_(j)%left/=0),dp),model%nodes_(j)%threshold, &
    model%nodes_(j)%impurity,model%nodes_(j)%weighted_n_samples,real(model%nodes_(j)%n_samples,dp),model%nodes_(j)%value]
  end do
  call compare(reshape(state,[size(state)]),'tree state')
 end subroutine
 subroutine smoke()
  type(pipeline)::pipe
  type(multi_output_regressor)::mr
  type(multi_output_classifier)::mc
  type(one_vs_rest_classifier)::ovr
  type(one_vs_one_classifier)::ovo
  type(output_code_classifier)::code
  type(gradient_boosting_regressor)::r,rd
  type(gradient_boosting_classifier)::g,gd
  real(dp)::x(24,5),y(24),weights(24),z(24,2)
  real(dp),allocatable::prediction(:),multi(:,:),proba(:,:),staged(:,:,:)
  integer::labels(24),targets(24,2),j
  integer,allocatable::predicted(:),many(:,:)
  do j=1,24
   x(j,:)=[real(mod(j,5),dp),0._dp,real(mod(j*j,7),dp),real(j,dp)/24,0._dp]
   y(j)=sin(real(j,dp));labels(j)=mod(j,3)*5-7;weights(j)=1+mod(j,3)
  end do
  train=csr_from_dense(x);r%n_estimators=4;g%n_estimators=4;r%random_state=11;g%random_state=11
  call r%fit(train,y,weights);rd=r;call rd%fit(x,y,weights)
  prediction=r%predict(train);call require(maxval(abs(prediction-rd%predict(x)))<1.e-10_dp,'sparse/dense native reg fit')
  call g%fit(train,labels,weights);gd=g;call gd%fit(csc_from_csr(train),labels,weights)
  proba=g%predict_proba(train);call require(maxval(abs(proba-gd%predict_proba(x)))<1.e-10_dp,'CSR/CSC native clf fit')
  allocate(pipe%steps(1));pipe%steps(1)%name='boost';allocate(pipe%steps(1)%model,source=r)
  call pipe%fit(train,y,weights)
  call require(maxval(abs(pipe%predict(train)-prediction))<1.e-10_dp,'sparse boosting pipeline reg')
  deallocate(pipe%steps(1)%model);allocate(pipe%steps(1)%model,source=g)
  call pipe%fit(train,labels,weights)
  predicted=pipe%predict_class(train);call require(all(predicted==g%predict(train)),'sparse boosting pipeline clf')
  z(:,1)=y;z(:,2)=2*y;targets(:,1)=labels;targets(:,2)=mod([(j,j=1,24)],2)
  call mr%fit(train,z,r,weights);multi=mr%predict(train)
  call require(maxval(abs(multi(:,1)-prediction))<1.e-10_dp,'sparse independent boosting reg')
  call mc%fit(train,targets,g,weights);many=mc%predict(train)
  call require(all(many(:,1)==g%predict(train)),'sparse independent boosting clf')
  call ovr%fit(train,labels,g,weights);predicted=ovr%predict(train);proba=ovr%predict_proba(train)
  call require(all(ieee_is_finite(proba)).and.size(predicted)==24,'sparse OVR boosting')
  call ovo%fit(train,labels,r,weights);predicted=ovo%predict(train)
  call require(size(predicted)==24,'sparse OVO boosting regression base')
  call code%fit(train,labels,g,weights);predicted=code%predict(train)
  call require(size(predicted)==24,'sparse output-code boosting')
  call require(ieee_is_finite(r%score(train,y,weights)).and.ieee_is_finite(g%score(train,labels,weights)), &
    'sparse weighted boosting scores')
 end subroutine
 subroutine memory()
  integer,parameter::n=2000,p=20000
  type(csr_matrix)::wide
  real(dp)::y(n)
  integer::i
  wide%n_rows=n;wide%n_cols=p;allocate(wide%indptr(n+1),wide%indices(2*n),wide%data(2*n))
  do i=1,n
   wide%indptr(i)=2*i-1;wide%indices(2*i-1:2*i)=[1,p]
   wide%data(2*i-1:2*i)=[real(mod(i,17),dp),real(mod(i,23),dp)];y(i)=mod(i,17)
  end do
  wide%indptr(n+1)=2*n+1;reg%n_estimators=3;reg%max_depth=2;reg%subsample=.7_dp
  reg%n_iter_no_change=2;reg%validation_fraction=.2_dp
  call reg%fit(wide,y);p_dummy_block:block
   real(dp),allocatable::pred(:)
   pred=reg%predict(wide);call require(all(ieee_is_finite(pred)),'wide sparse boosting training')
  end block p_dummy_block
  print *,'wide sparse boosting memory passed',reg%n_estimators_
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
  case('unfitted');pred=reg%predict(train);return
  case('width')
   call reg%fit(train,y);query=csr_from_dense(x(:,:1));pred=reg%predict(query);return
  end select
  call reg%fit(train,y,weights)
 end subroutine
end program
