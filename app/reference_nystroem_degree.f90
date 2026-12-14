program reference_nystroem_degree
  use sklearn_kernel_approximation,only:nystroem
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  implicit none
  type(nystroem)::model
  type(csr_matrix)::xcsr,qcsr
  real(dp),allocatable::x(:,:),q(:,:),z(:,:),t(:,:)
  real(dp)::degree,query_degree,gamma,coef0
  integer::n,p,m,k,seed,train,query,kernel,i
  read(*,*)n,p,m,k,seed,train,query,kernel
  read(*,*)degree,query_degree,gamma,coef0
  allocate(x(n,p),q(m,p))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  model%n_components=k;model%random_state=seed;model%degree=degree;model%gamma=gamma;model%coef0=coef0
  select case(kernel)
  case(0);model%kernel='poly'
  case(1);model%kernel='polynomial'
  case(2);model%kernel='rbf'
  case(3);model%kernel='precomputed'
  case(4);model%kernel='callable';model%kernel_callback=>callback
  end select
  if(train==0)then
    z=model%fit_transform(x)
  else
    xcsr=encode(x,train);z=model%fit_transform(xcsr)
  end if
  model%degree=query_degree
  if(query==0)then
    t=model%transform(q)
  else
    qcsr=encode(q,query);t=model%transform(qcsr)
  end if
  print *,size(model%component_indices_)
  write(*,*)model%component_indices_
  call emit(model%normalization_);call emit(z);call emit(t)
contains
  subroutine emit(a)
    real(dp),intent(in)::a(:,:)
    print *,size(a,1),size(a,2)
    write(*,'(*(ES26.17E3,1X))')reshape(a,[size(a)])
  end subroutine
  function encode(a,kind)result(s)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::kind
    type(csr_matrix)::s
    real(dp),allocatable::values(:)
    integer,allocatable::ptr(:),cols(:)
    integer::i,j,pos,n,p
    if(kind==1)then
      s=csr_from_dense(a);return
    end if
    n=size(a,1);p=size(a,2);allocate(ptr(n+1),cols(3*n*p),values(3*n*p));pos=1
    do i=1,n
      ptr(i)=pos
      do j=p,1,-1
        cols(pos:pos+2)=j;values(pos:pos+2)=[.25_dp*a(i,j),.75_dp*a(i,j),0._dp];pos=pos+3
      end do
    end do
    ptr(n+1)=pos;s=csr_from_arrays(n,p,ptr,cols,values)
  end function
  function callback(a,b)result(v)
    real(dp),intent(in)::a(:),b(:)
    real(dp)::v
    v=dot_product(a,b)+1
  end function
end program
