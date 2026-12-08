program test_tree_class_queries
 use sklearn_common,only:dp,require
 use sklearn_tree,only:decision_tree_classifier,extra_tree_classifier,tree_probability
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_csc,only:csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite,ieee_is_negative,ieee_value,ieee_quiet_nan
 implicit none
 class(decision_tree_classifier),allocatable::model
 type(csr_matrix)::train,s
 type(tree_probability),allocatable::prob(:),logs(:)
 real(dp)::x(12,3),w(12),maximum=0
 integer::y(12,3),kind,seed,outputs,storage,criterion,weightmode,u,ncases,queries,c,querymode,n,nnz,j,i,groups=0,nanpairs=0,infpairs=0
 integer,allocatable::ptr(:),idx(:)
 real(dp),allocatable::q(:,:),data(:),a(:,:)
 logical::checked,with_log
 character(512)::arg
 call get_command_argument(1,arg)
 if(trim(arg)=='memory')then
  call memory();stop
 end if
 if(len_trim(arg)==0)then
  call smoke();print *,'tree classifier query native passed';stop
 end if
 if(trim(arg)=='unfitted'.or.trim(arg)=='sparse_nan'.or.trim(arg)=='empty_log'.or.trim(arg)=='width')then
  call guards(trim(arg));error stop 'invalid log query accepted'
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)ncases
 do c=1,ncases
  read(u,*)kind,seed,outputs,storage,criterion,weightmode,queries
  read(u,*)x;read(u,*)y;read(u,*)w
  if(kind==1)then
   allocate(model,source=decision_tree_classifier())
  else
   allocate(model,source=extra_tree_classifier())
  end if
  model%max_depth=3;model%random_state=seed
  select case(criterion)
  case(0);model%criterion='gini'
  case(1);model%criterion='entropy'
  case(2);model%criterion='log_loss'
  end select
  train=csr_from_dense(x)
  select case(storage)
  case(0)
   if(outputs==1)then
    call model%fit(x,y(:,1),w)
   else
    call model%fit(x,y(:,:outputs),w)
   end if
  case(1)
   if(outputs==1)then
    call model%fit(train,y(:,1),w)
   else
    call model%fit(train,y(:,:outputs),w)
   end if
  case(2)
   if(outputs==1)then
    call model%fit(csc_from_csr(train),y(:,1),w)
   else
    call model%fit(csc_from_csr(train),y(:,:outputs),w)
   end if
  end select
  do i=1,queries
   read(u,*)querymode,n,j;checked=j==1;with_log=checked
   if(mod(querymode,2)==0)then
    allocate(q(n,3));read(u,*)q
    a=real(model%predict_multi(q,check_input=checked),dp);call check(a,'labels')
    if(outputs==1)call check(reshape(real(model%predict(q,check_input=checked),dp),[n,1]),'scalar labels')
    prob=model%predict_proba_multi(q,check_input=checked)
    if(with_log)logs=model%predict_log_proba_multi(q)
    if(outputs==1.and.with_log)call check(model%predict_log_proba(q),'scalar log probabilities')
    deallocate(q)
   else
    read(u,*)nnz;allocate(ptr(n+1),idx(nnz),data(nnz));read(u,*)ptr;read(u,*)idx;read(u,*)data
    s=csr_from_arrays(n,3,ptr,idx,data);deallocate(ptr,idx,data)
    a=real(model%predict_multi(s,check_input=checked),dp);call check(a,'labels')
    if(outputs==1)call check(reshape(real(model%predict(s,check_input=checked),dp),[n,1]),'scalar labels')
    prob=model%predict_proba_multi(s,check_input=checked)
    if(with_log)logs=model%predict_log_proba_multi(s)
    if(outputs==1.and.with_log)call check(model%predict_log_proba(s),'scalar log probabilities')
   end if
   do j=1,outputs
    call check(prob(j)%values,'probabilities')
    if(with_log)call check(logs(j)%values,'log probabilities')
   end do
  end do
  deallocate(model)
 end do
 close(u);print *,'tree classifier query references passed',ncases,groups,nanpairs,infpairs,maximum
contains
 subroutine check(a,label)
  real(dp),intent(in)::a(:,:)
  character(*),intent(in)::label
  real(dp),allocatable::b(:,:)
  integer::i,j
  logical::ok
  allocate(b(size(a,1),size(a,2)));read(u,*)b;groups=groups+1
  do j=1,size(a,2)
   do i=1,size(a,1)
    ok=.false.
    if(ieee_is_nan(a(i,j)).or.ieee_is_nan(b(i,j)))then
     ok=ieee_is_nan(a(i,j)).and.ieee_is_nan(b(i,j));if(ok)nanpairs=nanpairs+1
    else if(.not.ieee_is_finite(a(i,j)).or..not.ieee_is_finite(b(i,j)))then
     ok=(.not.ieee_is_finite(a(i,j))).and.(.not.ieee_is_finite(b(i,j)))
     if(ok)ok=ieee_is_negative(a(i,j)).eqv.ieee_is_negative(b(i,j))
     if(ok)infpairs=infpairs+1
    else
     maximum=max(maximum,abs(a(i,j)-b(i,j)));ok=abs(a(i,j)-b(i,j))<=2.e-10_dp*(1+abs(b(i,j)))
    end if
    if(.not.ok)then
     print *,'case',c,kind,seed,outputs,storage,criterion,weightmode,querymode,trim(label),i,j,a(i,j),b(i,j)
     error stop 'tree query mismatch'
    end if
   end do
  end do
 end subroutine
 subroutine smoke()
  use,intrinsic::ieee_exceptions,only:ieee_set_flag,ieee_get_flag,ieee_invalid,ieee_divide_by_zero
  type(decision_tree_classifier)::t
  type(csr_matrix)::s
  real(dp)::x(4,1)
  real(dp),allocatable::logs(:,:)
  logical::flag
  x(:,1)=[0._dp,1._dp,2._dp,3._dp];call t%fit(x,[-1,-1,7,7]);s=csr_from_dense(x)
  call ieee_set_flag(ieee_invalid,.false.);call ieee_set_flag(ieee_divide_by_zero,.false.)
  logs=t%predict_log_proba(s);call require(logs(1,1)==0.and..not.ieee_is_finite(logs(1,2)),'zero class probability log')
  call ieee_get_flag(ieee_invalid,flag);call require(.not.flag,'log probabilities raised invalid')
  call ieee_get_flag(ieee_divide_by_zero,flag);call require(.not.flag,'log probabilities raised zero division')
  s%data(1)=ieee_value(0._dp,ieee_quiet_nan)
  call require(size(t%predict(s,check_input=.false.))==4,'unchecked sparse labels')
 end subroutine
 subroutine guards(mode)
  character(*),intent(in)::mode
  type(decision_tree_classifier)::t
  type(csr_matrix)::s
  real(dp)::x(4,1)
  real(dp),allocatable::logs(:,:)
  x(:,1)=[0._dp,1._dp,2._dp,3._dp]
  if(mode/='unfitted')call t%fit(x,[-1,-1,7,7])
  s=csr_from_dense(x)
  select case(mode)
  case('sparse_nan');s%data(1)=ieee_value(0._dp,ieee_quiet_nan)
  case('empty_log');s=csr_from_arrays(0,1,[1],[integer::],[real(dp)::])
  case('width');s%n_cols=2
  end select
  logs=t%predict_log_proba(s)
 end subroutine
 subroutine memory()
  type(decision_tree_classifier)::t
  type(csr_matrix)::s
  real(dp)::x(4,1)
  real(dp),allocatable::logs(:,:)
  integer,allocatable::ptr(:),col(:),labels(:)
  real(dp),allocatable::v(:)
  integer::n,p,i
  x(:,1)=[0._dp,1._dp,2._dp,3._dp];call t%fit(x,[-1,-1,7,7]);p=1000000000;n=10000
  t%n_features_in_=p;t%nodes_(1)%feature=p;allocate(ptr(n+1),col(n),v(n))
  ptr=[(i,i=1,n+1)];col=p;v=[(3._dp*mod(i,2),i=1,n)];s=csr_from_arrays(n,p,ptr,col,v)
  logs=t%predict_log_proba(s);labels=t%predict(s,check_input=.false.)
  do i=1,n
   if(mod(i,2)==0)then
    call require(labels(i)==-1.and.logs(i,1)==0.and..not.ieee_is_finite(logs(i,2)),'wide class zero')
   else
    call require(labels(i)==7.and.logs(i,2)==0.and..not.ieee_is_finite(logs(i,1)),'wide class one')
   end if
  end do
  print *,'wide tree classifier queries passed'
 end subroutine
end program
