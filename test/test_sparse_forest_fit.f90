program test_sparse_forest_fit
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
 use sklearn_ensemble,only:random_forest_regressor,extra_trees_regressor,random_forest_classifier,extra_trees_classifier
 use sklearn_pipeline,only:pipeline
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_tree,only:tree_probability
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite,ieee_value,ieee_quiet_nan
 implicit none
 class(random_forest_regressor),allocatable::reg
 class(random_forest_classifier),allocatable::clf
 type(pipeline)::pipe
 type(transformed_target_regressor)::target
 type(csr_matrix)::train,query,path
 type(csc_matrix)::columns
 type(tree_probability),allocatable::prob(:)
 real(dp)::yr(24,2),q(9,5),w(24),maximum=0
 integer::yc(24,2),kind,seed,outputs,setting,control,boot,storage,stages,stage,nt,c,ncases,u,nstored,i,j,k,nodes,groups=0,nonfinite=0
 integer,allocatable::ptr(:),idx(:),samples(:,:),offset(:)
 real(dp),allocatable::data(:),prediction(:,:),state(:,:),values(:,:),a(:,:)
 character(512)::arg
 call get_command_argument(1,arg)
 if(trim(arg)=='memory')then
  call memory();stop
 end if
 if(trim(arg)=='nan'.or.trim(arg)=='weights'.or.trim(arg)=='oob_without_bootstrap'.or.trim(arg)=='max_samples'.or.trim(arg)=='monotonic_multi')then
  call guards(trim(arg));error stop 'invalid forest fit accepted'
 end if
 if(len_trim(arg)==0)then
  call smoke();print *,'sparse forest fit native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)ncases
 do c=1,ncases
  read(u,*)kind,seed,outputs,setting,control,boot,storage,stages
  read(u,*)yr;read(u,*)yc;read(u,*)q;read(u,*)w;read(u,*)nstored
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
    allocate(reg,source=random_forest_regressor())
   else
    allocate(reg,source=extra_trees_regressor())
   end if
   reg%random_state=seed;reg%max_depth=4;reg%warm_start=stages>1
   select case(setting)
   case(0);reg%criterion='squared_error'
   case(1);reg%criterion='absolute_error'
   case(2);reg%criterion='poisson'
   case(3);reg%criterion='friedman_mse'
   end select
   if(boot==1)then
    call reg%set_bootstrap(.true.);call reg%set_max_samples(.75_dp);reg%oob_score=.true.
   else if(boot==2)then
    call reg%set_bootstrap(.false.)
   end if
   if(control>0)then
    call reg%set_max_features(3);call reg%set_min_samples_leaf(.08_dp);call reg%set_min_samples_split(.17_dp)
    reg%max_leaf_nodes=5;reg%ccp_alpha=.005_dp;reg%min_weight_fraction_leaf=.03_dp
   end if
   if(control==2)reg%monotonic_cst=[1,0,-1,0,0]
   do stage=1,stages
    read(u,*)nt;reg%n_estimators=nt
    if(storage==3)then
     if(outputs==1)then
      call reg%fit(columns,yr(:,1),w)
     else
      call reg%fit(columns,yr,w)
     end if
    else
     if(outputs==1)then
      call reg%fit(train,yr(:,1),w)
     else
      call reg%fit(train,yr,w)
     end if
    end if
    if(stage==stages)then
     pipe=pipeline();allocate(pipe%steps(1));pipe%steps(1)%name='forest';allocate(pipe%steps(1)%model,source=reg)
     target=transformed_target_regressor();allocate(target%regressor,source=reg)
     if(outputs==1)then
      call pipe%fit(train,yr(:,1),w);call target%fit(train,yr(:,1),w)
     else
      call pipe%fit(train,yr,w);call target%fit(train,yr,w)
     end if
     call equal(pipe%predict_matrix(query),reg%predict_multi(query),'sparse forest Pipeline')
     call equal(target%predict_matrix(query),reg%predict_multi(query),'sparse forest target wrapper')
    end if
    prediction=reg%predict_multi(query);call equal(prediction,reg%predict_multi(q),'regression storage');call check(prediction,'regression')
    call vector(reg%feature_importances_,'forest importance');call check(real(reg%apply(query),dp),'leaves')
    path=reg%decision_path(query,offset);call check(path%to_dense(),'path');call vector(real(offset,dp),'path offsets')
    samples=reg%estimators_samples();call check(real(samples,dp),'bootstrap samples')
    if(boot==1)then
     call vector(real(reg%oob_counts_,dp),'OOB counts')
     if(outputs==1)then
      call vector(reg%oob_prediction_,'OOB prediction')
     else
      call check(reg%oob_prediction_multi_,'OOB prediction')
     end if
     call vector([reg%oob_score_],'OOB score')
    end if
    do k=1,nt
     call vector([real(reg%estimators_(k)%random_state,dp)],'component seed')
     nodes=reg%estimators_(k)%node_count_;read(u,*)i;call require(i==nodes,'component node count')
     allocate(state(nodes,7),values(nodes,outputs))
     do i=1,nodes
      associate(t=>reg%estimators_(k)%nodes_(i))
       state(i,:)=[real(t%left,dp),real(t%right,dp),real(t%feature,dp),t%threshold,t%impurity,real(t%n_samples,dp),t%weighted_n_samples];values(i,:)=t%values
      end associate
     end do
     call check(state,'component state');call check(values,'component values');deallocate(state,values)
    end do
   end do
   deallocate(reg)
  else
   if(kind==5)then
    allocate(clf,source=random_forest_classifier())
   else
    allocate(clf,source=extra_trees_classifier())
   end if
   clf%random_state=seed;clf%max_depth=4;clf%warm_start=stages>1
   select case(setting)
   case(0);clf%criterion='gini'
   case(1);clf%criterion='entropy'
   case(2);clf%criterion='log_loss'
   end select
   if(boot==1)then
    call clf%set_bootstrap(.true.);call clf%set_max_samples(.75_dp);clf%oob_score=.true.
   else if(boot==2)then
    call clf%set_bootstrap(.false.)
   end if
   if(control>0)then
    call clf%set_max_features(3);call clf%set_min_samples_leaf(.08_dp);call clf%set_min_samples_split(.17_dp)
    clf%max_leaf_nodes=5;clf%ccp_alpha=.005_dp;clf%min_weight_fraction_leaf=.03_dp;clf%class_weight='balanced'
    if(boot==1)clf%class_weight='balanced_subsample'
   end if
   if(control==2)clf%monotonic_cst=[1,0,-1,0,0]
   do stage=1,stages
    read(u,*)nt;clf%n_estimators=nt
    if(storage==3)then
     if(outputs==1)then
      call clf%fit(columns,yc(:,1),w)
     else
      call clf%fit(columns,yc,w)
     end if
    else
     if(outputs==1)then
      call clf%fit(train,yc(:,1),w)
     else
      call clf%fit(train,yc,w)
     end if
    end if
    if(stage==stages)then
     pipe=pipeline();allocate(pipe%steps(1));pipe%steps(1)%name='forest';allocate(pipe%steps(1)%model,source=clf)
     if(outputs==1)then
      call pipe%fit(train,yc(:,1),w)
     else
      call pipe%fit(train,yc,w)
     end if
     call equal(real(pipe%predict_class_matrix(query),dp),real(clf%predict_multi(query),dp),'sparse forest classification Pipeline')
    end if
    prediction=real(clf%predict_multi(query),dp);call equal(prediction,real(clf%predict_multi(q),dp),'classification storage');call check(prediction,'classification')
    prob=clf%predict_proba_multi(query);do j=1,outputs;call check(prob(j)%values,'probability');end do
    call vector(clf%feature_importances_,'forest importance');call check(real(clf%apply(query),dp),'leaves')
    path=clf%decision_path(query,offset);call check(path%to_dense(),'path');call vector(real(offset,dp),'path offsets')
    samples=clf%estimators_samples();call check(real(samples,dp),'bootstrap samples')
    if(boot==1)then
     call vector(real(clf%oob_counts_,dp),'OOB counts')
     if(outputs==1)then
      call check(clf%oob_decision_function_,'OOB probability')
     else
      do j=1,outputs;call check(clf%oob_decision_function_multi_(j)%values,'OOB probability');end do
     end if
     call vector([clf%oob_score_],'OOB score')
    end if
    do k=1,nt
     call vector([real(clf%estimators_(k)%random_state,dp)],'component seed')
     nodes=clf%estimators_(k)%node_count_;read(u,*)i;call require(i==nodes,'component node count')
     allocate(state(nodes,7),values(nodes,sum(clf%estimators_(k)%n_classes_)))
     do i=1,nodes
      associate(t=>clf%estimators_(k)%nodes_(i))
       state(i,:)=[real(t%left,dp),real(t%right,dp),real(t%feature,dp),t%threshold,t%impurity,real(t%n_samples,dp),t%weighted_n_samples]
       if(outputs==1)then
        values(i,:)=t%probability
       else
        values(i,:)=t%values
       end if
      end associate
     end do
     call check(state,'component state');call check(values,'component values');deallocate(state,values)
    end do
   end do
   deallocate(clf)
  end if
 end do
 close(u);print *,'sparse forest references passed',ncases,groups,nonfinite,maximum
contains
 subroutine equal(a,b,label)
  real(dp),intent(in)::a(:,:),b(:,:)
  character(*),intent(in)::label
  integer::i,j
  call require(all(shape(a)==shape(b)),label//' shape')
  do j=1,size(a,2)
   do i=1,size(a,1)
    if(ieee_is_nan(a(i,j)).and.ieee_is_nan(b(i,j)))cycle
    call require(ieee_is_finite(a(i,j)).and.ieee_is_finite(b(i,j)),label//' nonfinite')
    if(abs(a(i,j)-b(i,j))>2.e-10_dp*(1+abs(b(i,j))))then
     print *,'case',c,kind,seed,outputs,setting,control,boot,storage,stage,trim(label),i,j,a(i,j),b(i,j)
     error stop 'reference mismatch'
    end if
   end do
  end do
 end subroutine
 subroutine check(a,label)
  real(dp),intent(in)::a(:,:)
  character(*),intent(in)::label
  real(dp),allocatable::expected(:,:)
  integer::i,j
  allocate(expected(size(a,1),size(a,2)));read(u,*)expected;call equal(a,expected,label);groups=groups+1
  do j=1,size(a,2)
   do i=1,size(a,1)
    if(ieee_is_finite(a(i,j)))then
     maximum=max(maximum,abs(a(i,j)-expected(i,j)))
    else
     nonfinite=nonfinite+1
    end if
   end do
  end do
  if(label=='component state')call require(all(a(:,[1,2,3,6])==expected(:,[1,2,3,6])),'exact component integer fields')
 end subroutine
 subroutine vector(a,label)
  real(dp),intent(in)::a(:)
  character(*),intent(in)::label
  call check(reshape(a,[size(a),1]),label)
 end subroutine
 subroutine guards(mode)
  character(*),intent(in)::mode
  type(random_forest_regressor)::r
  type(csr_matrix)::s
  real(dp)::weights(4)
  r%n_estimators=3;weights=1;s=csr_from_arrays(4,1,[1,2,3,4,5],[1,1,1,1],[0._dp,1._dp,2._dp,3._dp])
  select case(mode)
  case('nan');s%data(1)=ieee_value(0._dp,ieee_quiet_nan)
  case('weights');weights(1)=ieee_value(0._dp,ieee_quiet_nan)
  case('oob_without_bootstrap');call r%set_bootstrap(.false.);r%oob_score=.true.
  case('max_samples');call r%set_max_samples(1.5_dp)
  case('monotonic_multi')
   r%monotonic_cst=[1];call r%fit(s,reshape([1._dp,2._dp,3._dp,4._dp,2._dp,3._dp,4._dp,5._dp],[4,2]));return
  end select
  call r%fit(s,[1._dp,2._dp,3._dp,4._dp],weights)
 end subroutine
 subroutine smoke()
  type(random_forest_regressor)::r
  type(extra_trees_classifier)::t
  type(csr_matrix)::s
  type(csc_matrix)::cs
  real(dp)::x(4,1)
  x(:,1)=[0._dp,1._dp,2._dp,3._dp];s=csr_from_dense(x);cs=csc_from_csr_local(s)
  r%n_estimators=3;call r%set_bootstrap(.false.);call r%fit(s,[1._dp,1._dp,3._dp,3._dp])
  call require(all(r%predict(s)==[1._dp,1._dp,3._dp,3._dp]),'CSR forest fit')
  t%n_estimators=3;call t%fit(cs,[-1,-1,7,7]);call require(all(t%predict(s)==[-1,-1,7,7]),'CSC ExtraTrees fit')
 end subroutine
 function csc_from_csr_local(s)result(cs)
  use sklearn_csc,only:csc_from_csr
  type(csr_matrix),intent(in)::s
  type(csc_matrix)::cs
  cs=csc_from_csr(s)
 end function
 subroutine memory()
  type(random_forest_regressor)::r
  type(csr_matrix)::s
  integer,allocatable::ptr(:),col(:)
  real(dp),allocatable::v(:),y(:)
  integer::n,p,i
  n=10000;p=100000;allocate(ptr(n+1),col(n),v(n),y(n));ptr=[(i,i=1,n+1)];col=p
  v=[(real(mod(i,2),dp),i=1,n)];y=2*v+1;s=csr_from_arrays(n,p,ptr,col,v)
  r%n_estimators=3;r%max_depth=2;r%oob_score=.true.;call r%set_max_samples(.75_dp);call r%fit(s,y)
  call require(all(r%predict(s)==y),'wide sparse forest fit')
  call require(all(r%oob_counts_>=0).and.size(r%oob_prediction_)==n,'wide sparse OOB outputs')
  print *,'wide sparse forest training passed'
 end subroutine
end program
