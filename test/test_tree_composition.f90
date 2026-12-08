program test_tree_composition
 use sklearn_pipeline,only:pipeline
 use sklearn_matrix_classification,only:classifier_matrix_response
 use sklearn_response_storage,only:matrix_prediction
 use sklearn_sparse_base_dispatch,only:sparse_labels,sparse_probabilities,sparse_regression
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_tree,only:decision_tree_regressor,decision_tree_classifier,extra_tree_regressor,extra_tree_classifier,tree_probability
 use sklearn_ensemble,only:random_forest_regressor,random_forest_classifier,extra_trees_regressor,extra_trees_classifier
 use sklearn_matrix_regression,only:predict_matrix_regressor
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_finite
 implicit none
 type(pipeline)::wide
 type(decision_tree_regressor)::tr
 type(extra_tree_regressor)::er
 type(decision_tree_classifier)::tc
 type(extra_tree_classifier)::ec
 type(random_forest_regressor)::fr
 type(extra_trees_regressor)::efr
 type(random_forest_classifier)::fc
 type(extra_trees_classifier)::efc
 type(csr_matrix)::s,path
 real(dp)::x(18,4),yr(18,2),q(7,4),w(18),qw(7)
 integer::yc(18,2),i,j,k,kind,outputs,seed,setting,mode,u,ncases,c,nstored
 integer,allocatable::ptr(:),idx(:)
 real(dp),allocatable::data(:),pred(:,:),expected(:,:),dense(:,:)
 character(512)::arg
 character(20)::criterion
 call get_command_argument(1,arg)
 do i=1,18
  x(i,:)=[real(mod(7*i,19),dp)/5,real(mod(i*i,23),dp)/7,sin(real(i,dp)),cos(real(i,dp))]
  yr(i,:)=[1+real(mod(3*i,11),dp),2+real(mod(i*i,13),dp)]
  yc(i,:)=[mod(i,3),mod(i/2,2)]
 end do
 q=x([1,4,7,10,13,16,18],:);q(1,:)=0;w=1;w(1:3)=0;qw=[1._dp,2._dp,1._dp,0._dp,3._dp,1._dp,2._dp]
 if(trim(arg)=='memory')then
  allocate(tr%nodes_(3));tr%node_count_=3;tr%n_features_in_=1000000000
  tr%nodes_(1)%left=2;tr%nodes_(1)%right=3;tr%nodes_(1)%feature=999999999;tr%nodes_(1)%threshold=.5_dp
  tr%nodes_(2)%value=-2;tr%nodes_(3)%value=7
  s=csr_from_arrays(3,tr%n_features_in_,[1,2,2,3],[999999999,999999999],[1._dp,0._dp])
  call require(all(tr%predict(s)==[7._dp,-2._dp,-2._dp]),'billion-column CSR tree')
  path=tr%decision_path(s);call require(path%nnz()==6,'wide CSR path')
  allocate(wide%steps(1));wide%steps(1)%name='wide';allocate(wide%steps(1)%model,source=decision_tree_regressor())
  call wide%fit(reshape([0._dp,1._dp],[2,1]),[0._dp,1._dp])
  wide%n_features_in_=tr%n_features_in_;wide%steps(1)%input_width_=tr%n_features_in_
  select type(model=>wide%steps(1)%model)
  type is(decision_tree_regressor);model=tr
  end select
  call require(all(wide%predict(s)==[7._dp,-2._dp,-2._dp]),'wide sparse pipeline prediction')
  print *,'wide sparse tree query passed';stop
 end if
 if(trim(arg)=='forest_sparse_fit')then
  allocate(wide%steps(1));wide%steps(1)%name='forest';allocate(wide%steps(1)%model,source=random_forest_regressor())
  s=csr_from_dense(x);call wide%fit(s,yr(:,1));pred=wide%predict_matrix(s)
  call require(all(shape(pred)==[18,1]),'sparse forest Pipeline fit');print *,'sparse forest Pipeline fit passed';stop
 end if
 if(trim(arg)=='forest_nan')then
  fr%n_estimators=3;call fr%fit(x,yr);s=csr_from_dense(q);s%data(1)=ieee_value(0._dp,ieee_quiet_nan)
  pred=fr%predict_multi(s);error stop 'forest sparse NaN accepted'
 end if
 if(trim(arg)=='duplicate_overflow')then
  call tr%fit(x,yr(:,1))
  s=csr_from_arrays(1,4,[1,3],[1,1],[3.4e38_dp,3.4e38_dp])
  pred=tr%predict_multi(s);error stop 'duplicate float32 overflow accepted'
 end if
 if(trim(arg)=='nan'.or.trim(arg)=='infinity'.or.trim(arg)=='overflow'.or.trim(arg)=='width'.or.trim(arg)=='empty')then
  call tr%fit(x,yr(:,1));s=csr_from_dense(q)
  select case(trim(arg))
  case('nan');s%data(1)=ieee_value(0._dp,ieee_quiet_nan)
  case('infinity');s%data(1)=ieee_value(0._dp,ieee_positive_inf)
  case('overflow');s%data(1)=huge(0._dp)
  case('width');s%n_cols=5
  case('empty');s=csr_from_arrays(0,4,[1],[integer::],[real(dp)::])
  end select
  pred=tr%predict_multi(s);error stop 'invalid sparse tree query accepted'
 end if
 u=0;ncases=8*2*2*3*3
 if(len_trim(arg)>0)then
  open(newunit=u,file=trim(arg),status='old');read(u,*)ncases
 end if
 do c=1,ncases
  if(u/=0)then
   read(u,*)kind,outputs,seed,setting,mode
   read(u,*)x;read(u,*)yr;read(u,*)yc;read(u,*)q;read(u,*)w
   read(u,*)nstored;allocate(ptr(8),idx(nstored),data(nstored))
   read(u,*)ptr;read(u,*)idx;read(u,*)data
   s=csr_from_arrays(7,4,ptr,idx,data);deallocate(ptr,idx,data)
  else
   kind=1+mod(c-1,8);outputs=1+mod((c-1)/8,2);seed=17+mod((c-1)/16,2)
   setting=mod((c-1)/32,3);mode=mod((c-1)/96,3)
   yc(:,1)=[(mod(i,merge(3,2,outputs==1)),i=1,18)]
   q=x([1,4,7,10,13,16,18],:);q(1,:)=0
   s=csr_from_dense(q,store_zeros=mode==1)
   if(mode==2)then
    ! Reverse each row; insert a misleading earlier duplicate of every feature.
    s%n_rows=7;s%n_cols=4
    if(allocated(s%data))deallocate(s%data,s%indices,s%indptr)
    allocate(s%data(56),s%indices(56),s%indptr(8));s%indptr=[(1+8*i,i=0,7)]
    do i=1,7
     do j=1,4
      k=(i-1)*8+j;s%indices(k)=5-j;s%data(k)=99
      s%indices(k+4)=5-j;s%data(k+4)=q(i,5-j)
     end do
    end do
    q=q+99
   end if
  end if
  select case(setting)
  case(0);criterion='squared_error'
  case(1);criterion='absolute_error'
  case(2);criterion='poisson'
  end select
  select case(kind)
  case(1);tr=decision_tree_regressor();call run_tr(tr)
  case(2);er=extra_tree_regressor();call run_tr(er)
  case(3);fr=random_forest_regressor();call run_fr(fr)
  case(4);efr=extra_trees_regressor();call run_fr(efr)
  case(5);tc=decision_tree_classifier();call run_tc(tc)
  case(6);ec=extra_tree_classifier();call run_tc(ec)
  case(7);fc=random_forest_classifier();call run_fc(fc)
  case(8);efc=extra_trees_classifier();call run_fc(efc)
  end select
 end do
 if(u==0)then
  outputs=2;yc(:,1)=[(mod(i,3),i=1,18)]
  tc=decision_tree_classifier();call run_tc(tc)
  fc=random_forest_classifier();call run_fc(fc)
 end if
 if(u/=0)close(u)
 ! NaNs in unchecked sparse traversal go right even when dense apply goes left.
 tr=decision_tree_regressor();allocate(tr%nodes_(3));tr%node_count_=3;tr%n_features_in_=4
 tr%nodes_(1)%left=2;tr%nodes_(1)%right=3;tr%nodes_(1)%feature=1;tr%nodes_(1)%missing_go_left=.true.
 tr%nodes_(2)%value=-1;tr%nodes_(3)%value=2
 s=csr_from_arrays(1,4,[1,3],[1,1],[1._dp,-.25_dp])
 call require(all(tr%apply(s)==3),'checked duplicate float32 sum')
 call require(all(tr%apply(s,check_input=.false.)==2),'unchecked duplicate last stored')
 tr%nodes_(1)%threshold=1
 s=csr_from_arrays(1,4,[1,2],[1],[1._dp+epsilon(0._dp)])
 call require(all(tr%apply(s)==2),'float32 boundary rounds left')
 s%data(1)=1._dp+1.e-7_dp
 call require(all(tr%apply(s)==3),'float32 boundary rounds right')
 tr%nodes_(1)%threshold=0
 s=csr_from_arrays(1,4,[1,2],[1],[ieee_value(0._dp,ieee_quiet_nan)])
 call require(all(tr%apply(s,check_input=.false.)==3),'unchecked sparse NaN goes right')
 path=tr%decision_path(s,check_input=.false.);call require(all(path%indices==[1,3]),'unchecked sparse NaN path')
 print *,'tree composition queries passed',ncases
contains
 subroutine equal(a,b,label)
  real(dp),intent(in)::a(:,:),b(:,:)
  character(*),intent(in)::label
  call require(all(shape(a)==shape(b)),label//' shape')
  call require(all(abs(a-b)<=2.e-10_dp*(1+abs(b))),label)
 end subroutine
 subroutine check(a,b,label,exact)
  real(dp),intent(in)::a(:,:),b(:,:)
  character(*),intent(in)::label
  logical,optional,intent(in)::exact
  real(dp),allocatable::ref(:,:)
  real(dp)::tol
  tol=2.e-10_dp;if(present(exact))then
   if(exact)tol=0
  end if
  call require(all(shape(a)==shape(b)),label//' shape')
  call require(all((a==b).or.(abs(a-b)<=tol*(1+abs(b)))),label//' dense/CSR')
  if(u/=0)then
   allocate(ref(size(a,1),size(a,2)));read(u,*)ref
   if(.not.all((a==ref).or.(abs(a-ref)<=tol*(1+abs(ref)))))then
    print *, 'case',c,kind,outputs,seed,setting,mode,trim(label)
    print *, 'native',a
    print *, 'source',ref
   end if
   call require(all((a==ref).or.(abs(a-ref)<=tol*(1+abs(ref)))),label//' sklearn')
  end if
 end subroutine
 subroutine check_path(a,b)
  type(csr_matrix),intent(in)::a,b
  call check(a%to_dense(),b%to_dense(),'decision path',.true.)
 end subroutine
 subroutine run_tr(model)
  class(decision_tree_regressor),intent(inout)::model
  type(csr_matrix)::a,b
  real(dp),allocatable::p(:,:),d(:,:)
  integer,allocatable::l(:,:),ld(:,:),offset(:),offsetd(:)
  type(tree_probability),allocatable::probs(:),probsd(:)
  type(pipeline)::pipe,nested,owned
  type(matrix_prediction)::response
  integer::t
  model%max_depth=3;model%random_state=seed;call model%set_max_features(4)
  model%criterion=criterion
  if(outputs==1)then
   call model%fit(x,yr(:,1),w)
  else
   call model%fit(x,yr,w)
  end if
  allocate(pipe%steps(1));pipe%steps(1)%name='tree';allocate(pipe%steps(1)%model,source=model)
  if(outputs==1)then
   call pipe%fit(x,yr(:,1),w)
  else
   call pipe%fit(x,yr,w)
  end if
  allocate(nested%steps(1));nested%steps(1)%name='nested';allocate(nested%steps(1)%model,source=pipe)
  if(outputs==1)then
   call nested%fit(x,yr(:,1),w)
  else
   call nested%fit(x,yr,w)
  end if
  owned=nested
  call equal(pipe%predict_matrix(s),model%predict_multi(s),'pipeline regression')
  call equal(nested%predict_matrix(s),model%predict_multi(s),'nested regression')
  call equal(owned%predict_matrix(s),model%predict_multi(s),'owned regression')
  if(outputs==1)call equal(reshape(sparse_regression(model,s),[7,1]),model%predict_multi(s),'sparse scalar regression')

  p=model%predict_multi(s);d=model%predict_multi(q);call check(p,d,'regression')
  call check(predict_matrix_regressor(model,s),d,'matrix bridge')
  if(outputs==1)call check(reshape(model%predict(s),[7,1]),d,'scalar regression')
  call check(reshape(real(model%apply(s),dp),[7,1]),reshape(real(model%apply(q),dp),[7,1]),'leaves',.true.)
  a=model%decision_path(s);b=model%decision_path(q);call check_path(a,b)
  if(outputs==1)then
   call check(reshape([model%score(s,yr([1,4,7,10,13,16,18],1),qw)],[1,1]),reshape([model%score(q,yr([1,4,7,10,13,16,18],1),qw)],[1,1]),'scalar score')
  else
   call check(reshape([model%score(s,yr([1,4,7,10,13,16,18],:),qw)],[1,1]),reshape([model%score(q,yr([1,4,7,10,13,16,18],:),qw)],[1,1]),'joint score')
  end if
 end subroutine
 subroutine run_fr(model)
  class(random_forest_regressor),intent(inout)::model
  type(csr_matrix)::a,b
  real(dp),allocatable::p(:,:),d(:,:)
  integer,allocatable::l(:,:),ld(:,:),offset(:),offsetd(:)
  type(tree_probability),allocatable::probs(:),probsd(:)
  type(pipeline)::pipe,nested,owned
  type(matrix_prediction)::response
  integer::t
  model%max_depth=3;model%random_state=seed;call model%set_max_features(4)
  model%criterion=criterion
  model%n_estimators=3;call model%set_bootstrap(.false.)
  if(outputs==1)then
   call model%fit(x,yr(:,1),w)
  else
   call model%fit(x,yr,w)
  end if
  allocate(pipe%steps(1));pipe%steps(1)%name='tree';allocate(pipe%steps(1)%model,source=model)
  if(outputs==1)then
   call pipe%fit(x,yr(:,1),w)
  else
   call pipe%fit(x,yr,w)
  end if
  allocate(nested%steps(1));nested%steps(1)%name='nested';allocate(nested%steps(1)%model,source=pipe)
  if(outputs==1)then
   call nested%fit(x,yr(:,1),w)
  else
   call nested%fit(x,yr,w)
  end if
  owned=nested
  call equal(pipe%predict_matrix(s),model%predict_multi(s),'pipeline regression')
  call equal(nested%predict_matrix(s),model%predict_multi(s),'nested regression')
  call equal(owned%predict_matrix(s),model%predict_multi(s),'owned regression')
  if(outputs==1)call equal(reshape(sparse_regression(model,s),[7,1]),model%predict_multi(s),'sparse scalar regression')

  p=model%predict_multi(s);d=model%predict_multi(q);call check(p,d,'regression')
  call check(predict_matrix_regressor(model,s),d,'matrix bridge')
  if(outputs==1)call check(reshape(model%predict(s),[7,1]),d,'scalar regression')
  call check(real(model%apply(s),dp),real(model%apply(q),dp),'leaves',.true.)
  a=model%decision_path(s,offset);b=model%decision_path(q,offsetd);call check_path(a,b)
  call check(reshape(real(offset,dp),[size(offset),1]),reshape(real(offsetd,dp),[size(offsetd),1]),'path offsets',.true.)
  if(outputs==1)then
   call check(reshape([model%score(s,yr([1,4,7,10,13,16,18],1),qw)],[1,1]),reshape([model%score(q,yr([1,4,7,10,13,16,18],1),qw)],[1,1]),'scalar score')
  else
   call check(reshape([model%score(s,yr([1,4,7,10,13,16,18],:),qw)],[1,1]),reshape([model%score(q,yr([1,4,7,10,13,16,18],:),qw)],[1,1]),'joint score')
  end if
 end subroutine
 subroutine run_tc(model)
  class(decision_tree_classifier),intent(inout)::model
  type(csr_matrix)::a,b
  real(dp),allocatable::p(:,:),d(:,:)
  integer,allocatable::l(:,:),ld(:,:),offset(:),offsetd(:)
  type(tree_probability),allocatable::probs(:),probsd(:)
  type(pipeline)::pipe,nested,owned
  type(matrix_prediction)::response
  integer::t
  model%max_depth=3;model%random_state=seed;call model%set_max_features(4)
  model%criterion='gini'
  if(setting==1)model%criterion='entropy'
  if(setting==2)model%criterion='log_loss'
  if(outputs==1)then
   call model%fit(x,yc(:,1),w)
  else
   call model%fit(x,yc,w)
  end if
  allocate(pipe%steps(1));pipe%steps(1)%name='tree';allocate(pipe%steps(1)%model,source=model)
  if(outputs==1)then
   call pipe%fit(x,yc(:,1),w)
  else
   call pipe%fit(x,yc,w)
  end if
  allocate(nested%steps(1));nested%steps(1)%name='nested';allocate(nested%steps(1)%model,source=pipe)
  if(outputs==1)then
   call nested%fit(x,yc(:,1),w)
  else
   call nested%fit(x,yc,w)
  end if
  owned=nested
  call equal(real(pipe%predict_class_matrix(s),dp),real(model%predict_multi(s),dp),'pipeline labels')
  call equal(real(nested%predict_class_matrix(s),dp),real(model%predict_multi(s),dp),'nested pipeline labels')
  call equal(real(owned%predict_class_matrix(s),dp),real(model%predict_multi(s),dp),'owned pipeline labels')
  probs=model%predict_proba_multi(s)
  response=pipe%response_matrix(s,'predict_proba')
  do t=1,outputs
   if(outputs==1)then
    call equal(response%values,probs(t)%values,'pipeline scalar probability')
    call equal(reshape(real(sparse_labels(model,s),dp),[7,1]),real(model%predict_multi(s),dp),'sparse scalar labels')
    call equal(sparse_probabilities(model,s),probs(t)%values,'sparse scalar probability')
   else
    call equal(response%outputs(t)%values,probs(t)%values,'pipeline joint probability')
    call require(all(response%outputs(t)%classes==model%classes_multi_(t)%values),'pipeline output classes')
   end if
  end do
  response=nested%response_matrix(s,'predict_log_proba')
  do t=1,outputs
   if(outputs==1)then
    call equal(exp(response%values),probs(t)%values,'pipeline scalar log probability')
   else
    call equal(exp(response%outputs(t)%values),probs(t)%values,'pipeline joint log probability')
   end if
  end do

  p=real(model%predict_multi(s),dp);d=real(model%predict_multi(q),dp)
  call check(p,d,'classification',.true.)
  probs=model%predict_proba_multi(s);probsd=model%predict_proba_multi(q)
  do t=1,outputs
   call check(probs(t)%values,probsd(t)%values,'probabilities')
  end do
  if(outputs==1)then
   call check(reshape(real(model%predict(s),dp),[7,1]),d,'scalar classification',.true.)
   call check(model%predict_proba(s),probsd(1)%values,'scalar probabilities')
  end if
  call check(reshape(real(model%apply(s),dp),[7,1]),reshape(real(model%apply(q),dp),[7,1]),'leaves',.true.)
  a=model%decision_path(s);b=model%decision_path(q);call check_path(a,b)
  if(outputs==1)then
   call check(reshape([model%score(s,yc([1,4,7,10,13,16,18],1),qw)],[1,1]),reshape([model%score(q,yc([1,4,7,10,13,16,18],1),qw)],[1,1]),'scalar score')
  else
   call check(reshape([model%score(s,yc([1,4,7,10,13,16,18],:),qw)],[1,1]),reshape([model%score(q,yc([1,4,7,10,13,16,18],:),qw)],[1,1]),'joint score')
  end if
 end subroutine
 subroutine run_fc(model)
  class(random_forest_classifier),intent(inout)::model
  type(csr_matrix)::a,b
  real(dp),allocatable::p(:,:),d(:,:)
  integer,allocatable::l(:,:),ld(:,:),offset(:),offsetd(:)
  type(tree_probability),allocatable::probs(:),probsd(:)
  type(pipeline)::pipe,nested,owned
  type(matrix_prediction)::response
  integer::t
  model%max_depth=3;model%random_state=seed;call model%set_max_features(4)
  model%criterion='gini'
  if(setting==1)model%criterion='entropy'
  if(setting==2)model%criterion='log_loss'
  model%n_estimators=3;call model%set_bootstrap(.false.)
  if(outputs==1)then
   call model%fit(x,yc(:,1),w)
  else
   call model%fit(x,yc,w)
  end if
  allocate(pipe%steps(1));pipe%steps(1)%name='tree';allocate(pipe%steps(1)%model,source=model)
  if(outputs==1)then
   call pipe%fit(x,yc(:,1),w)
  else
   call pipe%fit(x,yc,w)
  end if
  allocate(nested%steps(1));nested%steps(1)%name='nested';allocate(nested%steps(1)%model,source=pipe)
  if(outputs==1)then
   call nested%fit(x,yc(:,1),w)
  else
   call nested%fit(x,yc,w)
  end if
  owned=nested
  call equal(real(pipe%predict_class_matrix(s),dp),real(model%predict_multi(s),dp),'pipeline labels')
  call equal(real(nested%predict_class_matrix(s),dp),real(model%predict_multi(s),dp),'nested pipeline labels')
  call equal(real(owned%predict_class_matrix(s),dp),real(model%predict_multi(s),dp),'owned pipeline labels')
  probs=model%predict_proba_multi(s)
  response=pipe%response_matrix(s,'predict_proba')
  do t=1,outputs
   if(outputs==1)then
    call equal(response%values,probs(t)%values,'pipeline scalar probability')
    call equal(reshape(real(sparse_labels(model,s),dp),[7,1]),real(model%predict_multi(s),dp),'sparse scalar labels')
    call equal(sparse_probabilities(model,s),probs(t)%values,'sparse scalar probability')
   else
    call equal(response%outputs(t)%values,probs(t)%values,'pipeline joint probability')
    call require(all(response%outputs(t)%classes==model%classes_multi_(t)%values),'pipeline output classes')
   end if
  end do
  response=nested%response_matrix(s,'predict_log_proba')
  do t=1,outputs
   if(outputs==1)then
    call equal(exp(response%values),probs(t)%values,'pipeline scalar log probability')
   else
    call equal(exp(response%outputs(t)%values),probs(t)%values,'pipeline joint log probability')
   end if
  end do

  p=real(model%predict_multi(s),dp);d=real(model%predict_multi(q),dp)
  call check(p,d,'classification',.true.)
  probs=model%predict_proba_multi(s);probsd=model%predict_proba_multi(q)
  do t=1,outputs
   call check(probs(t)%values,probsd(t)%values,'probabilities')
  end do
  probs=model%predict_log_proba_multi(s);probsd=model%predict_log_proba_multi(q)
  do t=1,outputs
   ! Compare zeros through exp to avoid infinity-minus-infinity traps.
   call check(exp(probs(t)%values),exp(probsd(t)%values),'log probabilities')
  end do
  if(outputs==1)then
   call check(reshape(real(model%predict(s),dp),[7,1]),d,'scalar classification',.true.)
   call check(model%predict_proba(s),model%predict_proba(q),'scalar probabilities')
   call check(exp(model%predict_log_proba(s)),exp(model%predict_log_proba(q)),'scalar log probabilities')
  end if
  call check(real(model%apply(s),dp),real(model%apply(q),dp),'leaves',.true.)
  a=model%decision_path(s,offset);b=model%decision_path(q,offsetd);call check_path(a,b)
  call check(reshape(real(offset,dp),[size(offset),1]),reshape(real(offsetd,dp),[size(offsetd),1]),'path offsets',.true.)
  if(outputs==1)then
   call check(reshape([model%score(s,yc([1,4,7,10,13,16,18],1),qw)],[1,1]),reshape([model%score(q,yc([1,4,7,10,13,16,18],1),qw)],[1,1]),'scalar score')
  else
   call check(reshape([model%score(s,yc([1,4,7,10,13,16,18],:),qw)],[1,1]),reshape([model%score(q,yc([1,4,7,10,13,16,18],:),qw)],[1,1]),'joint score')
  end if
 end subroutine
end program
