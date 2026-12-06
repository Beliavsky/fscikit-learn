program test_callable_diffusion
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_semi_supervised,only:label_propagation,label_spreading,diffusion_affinity
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  use,intrinsic::ieee_exceptions,only:ieee_invalid,ieee_get_halting_mode,ieee_get_flag
  implicit none
  type(label_propagation)::model,copy,named
  type(label_spreading)::spreading
  type(csr_matrix)::x,q
  real(dp)::a(6,2),b(2,2)
  real(dp),allocatable::prob(:,:),saved(:,:)
  integer::labels(6),i,mode=0,calls=0
  logical::wide=.false.,halt_before,halt_after,flag_before,flag_after
  character(32)::argument
  call get_command_argument(1,argument)
  a(:,1)=[0._dp,1._dp,2._dp,10._dp,11._dp,12._dp];a(:,2)=0
  b=a([2,4],:);labels=[-7,-1,-1,11,-1,-1]
  x=csr_from_dense(a);q=csr_from_dense(b)
  model%kernel='callable';model%kernel_function=>dd;model%sparse_kernel_function=>ss
  model%kernel_dense_sparse=>ds;model%kernel_sparse_dense=>sd
  select case(trim(argument))
  case('unset_dense');nullify(model%kernel_function);call model%fit(a,labels)
  case('unset_sparse');nullify(model%sparse_kernel_function);call model%fit(x,labels)
  case('unset_ds');call model%fit(a,labels);nullify(model%kernel_dense_sparse);prob=model%predict_proba(q)
  case('unset_sd');call model%fit(x,labels);nullify(model%kernel_sparse_dense);prob=model%predict_proba(b)
  case('empty');mode=1;call model%fit(a,labels)
  case('both');mode=2;call model%fit(a,labels)
  case('dense_shape');mode=3;call model%fit(a,labels)
  case('csr_shape');mode=4;call model%fit(x,labels)
  case('query_shape');call model%fit(a,labels);mode=3;prob=model%predict_proba(b)
  end select
  if(len_trim(argument)>0.and.trim(argument)/='memory')error stop 'callback rejection was not raised'
  if(trim(argument)=='memory')then
    wide=.true.
    x=csr_from_arrays(10000,1000000000,[(i,i=1,10001)],spread(1,1,10000),[(real(i,dp),i=1,10000)])
    q=csr_from_arrays(4,1000000000,[1,2,3,4,5],[1,1,1,1],[1._dp,2._dp,3._dp,4._dp])
    model%max_iter=2;model%tol=0
    block
      integer::large_labels(10000)
      large_labels=-1;large_labels(1)=-7;large_labels(10000)=11
      call model%fit(x,large_labels)
    end block
    prob=model%predict_proba(q)
    call require(.not.allocated(model%x_),'Wide callable diffusion retains CSR features')
    call require(all(prob(1,:)==[1._dp,0._dp]).and.all(ieee_is_nan(prob(2:,:))), &
      'Wide sparse affinity graph preserves disconnected query probabilities')
    print *, 'Wide callable diffusion: PASS';stop
  end if
  model%tol=1.e-10_dp;named%tol=model%tol;named%gamma=.4_dp
  call model%fit(a,labels);call named%fit(a,labels)
  call require(maxval(abs(model%label_distributions_-named%label_distributions_))<1.e-12_dp,'Callable/named affinity fitting')
  saved=model%predict_proba(b)
  call require(maxval(abs(saved-model%predict_proba(q)))<1.e-14_dp,'Dense/CSR callback queries')
  copy=model;call require(associated(copy%kernel_function).and.associated(copy%sparse_kernel_function), &
    'Assignment preserves callback associations')
  call model%fit(x,labels)
  call require(.not.allocated(model%x_),'Callable CSR fit does not allocate dense features')
  call require(maxval(abs(saved-model%predict_proba(b)))<1.e-12_dp,'CSR/dense callback query')
  x%data=999
  call require(maxval(abs(saved-model%predict_proba(q)))<1.e-12_dp,'Callable model owns fitted CSR data')
  call require(all(copy%predict(b)==[-7,11]),'Copied callable model predictions')
  i=calls
  model%kernel='rbf';model%gamma=.4_dp;call model%fit(a,labels)
  call require(maxval(abs(saved-model%predict_proba(b)))<1.e-12_dp,'Refit switches away from callbacks')
  call require(calls==i,'Named refit bypasses associated callbacks')
  spreading%kernel='callable';spreading%kernel_function=>dd;spreading%sparse_kernel_function=>ss
  spreading%kernel_sparse_dense=>sd;spreading%kernel_dense_sparse=>ds
  call spreading%fit(a,labels)
  prob=spreading%predict_proba(q)
  call require(maxval(abs(sum(prob,dim=2)-1))<1.e-14_dp,'Spreading callable probabilities normalize')
  call ieee_get_halting_mode(ieee_invalid,halt_before);call ieee_get_flag(ieee_invalid,flag_before)
  wide=.true.;x=csr_from_dense(a);q=csr_from_dense(b);model%kernel='callable'
  call model%fit(x,labels);prob=model%predict_proba(q)
  call ieee_get_halting_mode(ieee_invalid,halt_after);call ieee_get_flag(ieee_invalid,flag_after)
  call require((halt_before.eqv.halt_after).and.(flag_before.eqv.flag_after),'Callback native computation preserves caller IEEE state')
  print *, 'Callable label diffusion lifecycle: PASS'
contains
  function dd(left,right)result(result)
    real(dp),intent(in)::left(:,:),right(:,:)
    type(diffusion_affinity)::result
    integer::i,j
    calls=calls+1
    if(mode==1)return
    allocate(result%dense(size(left,1),size(right,1)));result%dense=0
    do i=1,size(left,1)
      do j=1,size(right,1);result%dense(i,j)=exp(-.4_dp*sum((left(i,:)-right(j,:))**2));end do
    end do
    if(mode==2)result%sparse=csr_from_dense(result%dense)
    if(mode==3)then
      deallocate(result%dense);allocate(result%dense(1,1));result%dense=1
    end if
  end function
  function ds(left,right)result(result)
    real(dp),intent(in)::left(:,:)
    type(csr_matrix),intent(in)::right
    type(diffusion_affinity)::result
    result=dd(left,right%to_dense())
  end function
  function sd(left,right)result(result)
    type(csr_matrix),intent(in)::left
    real(dp),intent(in)::right(:,:)
    type(diffusion_affinity)::result
    result=dd(left%to_dense(),right)
  end function
  function ss(left,right)result(result)
    type(csr_matrix),intent(in)::left,right
    type(diffusion_affinity)::result,temporary
    integer::i,n,m
    n=left%n_rows;m=right%n_rows
    if(wide)then
      result%sparse=csr_from_arrays(n,m,[(1+min(i,m),i=0,n)],[(i,i=1,min(n,m))],spread(1._dp,1,min(n,m)))
    else
      temporary=dd(left%to_dense(),right%to_dense())
      result%sparse=csr_from_dense(temporary%dense,store_zeros=.true.)
      if(mode==4)result%sparse%n_cols=m+1
    end if
  end function
end program
