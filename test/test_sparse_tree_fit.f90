program test_sparse_tree_fit
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csc_from_csr,csr_from_csc
 use sklearn_pipeline,only:pipeline
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_tree,only:decision_tree_regressor,extra_tree_regressor,decision_tree_classifier,extra_tree_classifier,tree_probability,tree_pruning_path
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 class(decision_tree_regressor),allocatable::reg
 class(decision_tree_classifier),allocatable::clf
 type(pipeline)::pipe,nested
 type(transformed_target_regressor)::target
 type(csr_matrix)::train,query,indicator
 type(csc_matrix)::columns
 type(tree_pruning_path)::path
 type(tree_probability),allocatable::prob(:)
 real(dp)::maximum_error=0
 integer::comparison_groups=0
 real(dp)::yr(24,3),q(9,5),w(24)
 integer::yc(24,3),kind,seed,outputs,setting,control,storage,c,ncases,u,nstored,i,j,nodes,steps
 real(dp),allocatable::data(:),pred(:,:),state(:,:),values(:,:),ref(:,:),importances(:),temporary(:)
 integer,allocatable::ptr(:),idx(:),leaves(:)
 character(512)::arg
 character(16)::criterion
 call get_command_argument(1,arg)
 if(trim(arg)=='memory')then
  call memory();stop
 end if
 if(len_trim(arg)==0)then
  call smoke();print *,'sparse tree fit native passed';stop
 end if
 if(trim(arg)=='nan'.or.trim(arg)=='infinity'.or.trim(arg)=='overflow'.or.trim(arg)=='weights'.or.trim(arg)=='width'.or.trim(arg)=='empty'.or.trim(arg)=='monotonic_multi')then
  allocate(reg,source=decision_tree_regressor());train=csr_from_arrays(2,1,[1,2,3],[1,1],[1._dp,2._dp]);w=1
  select case(trim(arg))
  case('nan');train%data(1)=ieee_value(0._dp,ieee_quiet_nan)
  case('infinity');train%data(1)=ieee_value(0._dp,ieee_positive_inf)
  case('overflow');train%data(1)=huge(0._dp)
  case('weights');w(1)=ieee_value(0._dp,ieee_quiet_nan)
  case('width');train%indices(1)=2
  case('empty');train=csr_from_arrays(0,1,[1],[integer::],[real(dp)::])
  case('monotonic_multi')
   reg%monotonic_cst=[1];call reg%fit(train,reshape([1._dp,2._dp,2._dp,3._dp],[2,2]));error stop 'joint monotonic accepted'
  end select
  call reg%fit(train,[1._dp,2._dp],w(:2));error stop 'invalid sparse training accepted'
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)ncases
 do c=1,ncases
  read(u,*)kind,seed,outputs,setting,control,storage
  read(u,*)yr;read(u,*)yc;read(u,*)q;read(u,*)w
  read(u,*)nstored
  if(storage==3)then
   allocate(ptr(6))
  else
   allocate(ptr(25))
  end if
  allocate(idx(nstored),data(nstored));read(u,*)ptr;read(u,*)idx;read(u,*)data
  if(storage==3)then
   columns=csc_from_arrays(24,5,ptr,idx,data);train=csr_from_csc(columns)
  else
   train=csr_from_arrays(24,5,ptr,idx,data)
  end if
  deallocate(ptr,idx,data);query=csr_from_dense(q)
  if(kind<=2)then
   if(kind==1)then
    allocate(reg,source=decision_tree_regressor())
   else
    allocate(reg,source=extra_tree_regressor())
   end if
   reg%random_state=seed;reg%max_depth=4
   select case(setting)
   case(0);reg%criterion='squared_error'
   case(1);reg%criterion='absolute_error'
   case(2);reg%criterion='poisson'
   case(3);reg%criterion='friedman_mse'
   end select
   if(control>0)then
    call reg%set_max_features(3);call reg%set_min_samples_leaf(.08_dp);call reg%set_min_samples_split(.17_dp)
    reg%max_leaf_nodes=5;reg%ccp_alpha=.005_dp;reg%min_weight_fraction_leaf=.03_dp
   end if
   if(control==2)reg%monotonic_cst=[1,0,-1,0,0]
   if(storage==3)then
    if(outputs==1)then
     call reg%fit(columns,yr(:,1),w);path=reg%cost_complexity_pruning_path(columns,yr(:,1),w)
    else
     call reg%fit(columns,yr(:,:outputs),w);path=reg%cost_complexity_pruning_path(columns,yr(:,:outputs),w)
    end if
   else
    if(outputs==1)then
     call reg%fit(train,yr(:,1),w);path=reg%cost_complexity_pruning_path(train,yr(:,1),w)
    else
     call reg%fit(train,yr(:,:outputs),w);path=reg%cost_complexity_pruning_path(train,yr(:,:outputs),w)
    end if
   end if
   pipe=pipeline();allocate(pipe%steps(1));pipe%steps(1)%name='tree';allocate(pipe%steps(1)%model,source=reg)
   target=transformed_target_regressor();allocate(target%regressor,source=reg)
   if(outputs==1)then
    call pipe%fit(train,yr(:,1),w);call target%fit(train,yr(:,1),w)
   else
    call pipe%fit(train,yr(:,:outputs),w);call target%fit(train,yr(:,:outputs),w)
   end if
   call equal(pipe%predict_matrix(query),reg%predict_multi(query),'sparse fit Pipeline regression')
   call equal(target%predict_matrix(query),reg%predict_multi(query),'sparse fit target regression')
   pred=reg%predict_multi(q);call check(pred,reg%predict_multi(query),'regression')
   nodes=reg%node_count_;allocate(state(nodes,7),values(nodes,outputs))
   do i=1,nodes
    state(i,:)=[real(reg%nodes_(i)%left,dp),real(reg%nodes_(i)%right,dp),real(reg%nodes_(i)%feature,dp),reg%nodes_(i)%threshold,reg%nodes_(i)%impurity,real(reg%nodes_(i)%n_samples,dp),reg%nodes_(i)%weighted_n_samples]
    values(i,:)=reg%nodes_(i)%values
   end do
   importances=reg%feature_importances_;leaves=reg%apply(query);indicator=reg%decision_path(query)
  else
   if(kind==5)then
    allocate(clf,source=decision_tree_classifier())
   else
    allocate(clf,source=extra_tree_classifier())
   end if
   clf%random_state=seed;clf%max_depth=4
   select case(setting)
   case(0);clf%criterion='gini'
   case(1);clf%criterion='entropy'
   case(2);clf%criterion='log_loss'
   end select
   if(control>0)then
    call clf%set_max_features(3);call clf%set_min_samples_leaf(.08_dp);call clf%set_min_samples_split(.17_dp)
    clf%max_leaf_nodes=5;clf%ccp_alpha=.005_dp;clf%min_weight_fraction_leaf=.03_dp;clf%class_weight='balanced'
   end if
   if(control==2)clf%monotonic_cst=[1,0,-1,0,0]
   if(storage==3)then
    if(outputs==1)then
     call clf%fit(columns,yc(:,1),w);path=clf%cost_complexity_pruning_path(columns,yc(:,1),w)
    else
     call clf%fit(columns,yc(:,:outputs),w);path=clf%cost_complexity_pruning_path(columns,yc(:,:outputs),w)
    end if
   else
    if(outputs==1)then
     call clf%fit(train,yc(:,1),w);path=clf%cost_complexity_pruning_path(train,yc(:,1),w)
    else
     call clf%fit(train,yc(:,:outputs),w);path=clf%cost_complexity_pruning_path(train,yc(:,:outputs),w)
    end if
   end if
   pipe=pipeline();allocate(pipe%steps(1));pipe%steps(1)%name='tree';allocate(pipe%steps(1)%model,source=clf)
   if(outputs==1)then
    call pipe%fit(train,yc(:,1),w)
   else
    call pipe%fit(train,yc(:,:outputs),w)
   end if
   call equal(real(pipe%predict_class_matrix(query),dp),real(clf%predict_multi(query),dp),'sparse fit Pipeline classification')
   pred=real(clf%predict_multi(q),dp);call check(pred,real(clf%predict_multi(query),dp),'classification')
   prob=clf%predict_proba_multi(query)
   do j=1,outputs;call check(prob(j)%values,prob(j)%values,'probabilities');end do
   nodes=clf%node_count_;allocate(state(nodes,7),values(nodes,sum(clf%n_classes_)))
   do i=1,nodes
    state(i,:)=[real(clf%nodes_(i)%left,dp),real(clf%nodes_(i)%right,dp),real(clf%nodes_(i)%feature,dp),clf%nodes_(i)%threshold,clf%nodes_(i)%impurity,real(clf%nodes_(i)%n_samples,dp),clf%nodes_(i)%weighted_n_samples]
    if(outputs==1)then
     values(i,:)=clf%nodes_(i)%probability
    else
     values(i,:)=clf%nodes_(i)%values
    end if
   end do
   importances=clf%feature_importances_;leaves=clf%apply(query);indicator=clf%decision_path(query)
  end if
  read(u,*)i;call require(i==nodes,'Source node count')
  call check(state,state,'complete tree');call check(values,values,'node values')
  call check(reshape(importances,[5,1]),reshape(importances,[5,1]),'importances')
  call check(reshape(real(leaves,dp),[9,1]),reshape(real(leaves,dp),[9,1]),'leaves')
  call check(indicator%to_dense(),indicator%to_dense(),'decision path')
  read(u,*)steps;call require(steps==size(path%ccp_alphas),'pruning path length')
  call check(reshape(path%ccp_alphas,[steps,1]),reshape(path%ccp_alphas,[steps,1]),'pruning alphas')
  call check(reshape(path%impurities,[steps,1]),reshape(path%impurities,[steps,1]),'pruning impurities')
  deallocate(state,values)
  if(allocated(reg))deallocate(reg)
  if(allocated(clf))deallocate(clf)
 end do
 close(u);print *,'sparse tree fit references passed',ncases,comparison_groups,maximum_error
contains
 subroutine equal(a,b,label)
  real(dp),intent(in)::a(:,:),b(:,:)
  character(*),intent(in)::label
  call require(all(shape(a)==shape(b)),label//' shape')
  call require(all(abs(a-b)<=2.e-10_dp*(1+abs(b))),label)
 end subroutine
 subroutine check(a,b,label)
  real(dp),intent(in)::a(:,:),b(:,:)
  character(*),intent(in)::label
  real(dp),allocatable::expected(:,:)
  call require(all(shape(a)==shape(b)),label//' query shape')
  call require(all(abs(a-b)<=2.e-10_dp*(1+abs(b))),label//' dense/CSR')
  allocate(expected(size(a,1),size(a,2)));read(u,*)expected
  comparison_groups=comparison_groups+1;maximum_error=max(maximum_error,maxval(abs(a-expected)))
  if(label=='complete tree')call require(all(a(:,[1,2,3,6])==expected(:,[1,2,3,6])),'exact integer tree fields')
  if(.not.all(abs(a-expected)<=2.e-10_dp*(1+abs(expected))))then
   print *,'case',c,kind,seed,outputs,setting,control,storage,trim(label)
   print *,'native',a;print *,'source',expected
  end if
  call require(all(abs(a-expected)<=2.e-10_dp*(1+abs(expected))),label//' sklearn')
 end subroutine
 subroutine smoke()
  type(decision_tree_regressor)::a,b
  type(extra_tree_classifier)::cl
  type(csr_matrix)::s
  type(csc_matrix)::cs
  real(dp)::x(4,2),y(4)
  x(:,1)=[0._dp,1._dp,2._dp,3._dp];x(:,2)=0;y=[0._dp,0._dp,2._dp,2._dp]
  s=csr_from_dense(x);cs=csc_from_csr(s);call a%fit(s,y);call b%fit(cs,y)
  call require(all(a%predict(x)==y).and.all(b%predict(s)==y),'sparse tree fits')
  cl%random_state=17;call cl%fit(s,[-1,-1,7,7]);call require(all(cl%predict(s)==[-1,-1,7,7]),'sparse ExtraTree classifier')
  path=a%cost_complexity_pruning_path(s,y);call require(all(path%ccp_alphas==[0._dp,1._dp]),'sparse pruning clone')
 end subroutine
 subroutine memory()
  type(decision_tree_regressor)::a
  type(csr_matrix)::s
  real(dp),allocatable::y(:),prediction(:)
  integer,allocatable::ptr(:),col(:)
  real(dp),allocatable::v(:)
  integer::n,p,i
  n=10000;p=100000;allocate(ptr(n+1),col(n),v(n),y(n))
  ptr=[(i,i=1,n+1)];col=p;v=[(real(mod(i,2),dp),i=1,n)];y=2*v+1
  s=csr_from_arrays(n,p,ptr,col,v);a%max_depth=2;call a%fit(s,y)
  prediction=a%predict(s);call require(all(prediction==y),'wide sparse tree training predictions')
  call require(a%node_count_==3.and.a%n_features_in_==p,'wide sparse trained stump')
  print *,'wide sparse tree training passed'
 end subroutine
end program
