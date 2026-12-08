! LIBSVM stored-node kernels and owned CSR sorting/gathers.
! sklearn 1.6.1 / LIBSVM BSD notices retained in LICENSES/.
module sklearn_libsvm_sparse
  use sklearn_common,only:dp,require
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::iso_c_binding,only:c_double
  use sklearn_blas_reduction,only:kernel_blas_inner_product=>ddot_lanes
  use sklearn_sparse,only:csr_matrix
  implicit none
  private
  public::libsvm_dense_gram
  public::sparse_inner,svm_sorted,sparse_rows,libsvm_sparse_gram,libsvm_scale_gamma,libsvm_dense_scale_gamma
  interface
    function svm_c_pow(x,y)bind(C,name='pow')result(value)
      import c_double
      real(c_double),value::x,y
      real(c_double)::value
    end function
  end interface
contains
  real(dp)function libsvm_dense_scale_gamma(x)result(gamma)
    real(dp),intent(in)::x(:,:)
    type(ieee_status_type)::status
    real(dp)::mean,variance,total
    integer(int64)::count,columns,first,block
    real(dp)::part
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(size(x,1)>0.and.size(x,2)>0,'SVM dense gamma design must be nonempty')
    count=size(x,kind=int64);columns=size(x,2,kind=int64)
    ! sklearn materializes C-order float64 data before NumPy population variance.
    ! Stream its default 8192-element ufunc reduction buffers and pairwise blocks
    ! without an additional full-size matrix.
    total=0
    do first=1_int64,count,8192_int64
      block=min(8192_int64,count-first+1);part=stream_sum(first,block,0._dp,.false.);total=total+part
    end do
    if(total==0)total=0._dp
    mean=total/real(count,dp)
    total=0
    do first=1_int64,count,8192_int64
      block=min(8192_int64,count-first+1);part=stream_sum(first,block,mean,.true.);total=total+part
    end do
    if(total==0)total=0._dp
    variance=total/real(count,dp);gamma=1
    if(variance/=0)gamma=1/(size(x,2)*variance)
    call ieee_set_status(status)
  contains
    recursive real(dp)function stream_sum(first,n,center,squares)result(value)
      integer(int64),intent(in)::first,n
      real(dp),intent(in)::center
      logical,intent(in)::squares
      real(dp)::buffer(128),point,left,right
      integer(int64)::split,index,i,j
      integer::k
      if(n<=128)then
        do k=1,int(n)
          index=first+k-2;i=index/columns+1;j=modulo(index,columns)+1;point=x(i,j)
          if(squares)then
            point=point-center;point=point*point
          end if
          buffer(k)=point
        end do
        value=numpy_sum(buffer(:int(n)))
      else
        split=n/2;split=split-modulo(split,8_int64)
        left=stream_sum(first,split,center,squares);right=stream_sum(first+split,n-split,center,squares)
        value=left+right
      end if
    end function
  end function
  real(dp)function libsvm_buffered_sum(values)result(total)
    real(dp),intent(in)::values(:)
    integer::first,last
    real(dp)::part
    total=0
    do first=1,size(values),8192
      last=min(first+8191,size(values));part=numpy_sum(values(first:last));total=total+part
    end do
  end function
  real(dp)function libsvm_scale_gamma(x,check_parameter)result(gamma)
    type(csr_matrix),intent(in)::x
    logical,optional,intent(in)::check_parameter
    type(ieee_status_type)::status
    real(dp)::rows(x%n_rows),square_rows(x%n_rows),scale,mean,variance,term
    real(dp),allocatable::values(:)
    integer,allocatable::keys(:),positions(:)
    integer::i,k,start,finish,capacity,slot,used,j,max_row
    logical::canonical
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call x%validate();call require(x%n_rows>0.and.x%n_cols>0,'SVM gamma design must be nonempty')
    ! sklearn _base.py / SciPy CSR mean: scale each entry, row matvec, NumPy sum.
    ! X.multiply(X) combines raw duplicates and reverses first-seen columns when
    ! either input is noncanonical; no feature-width workspace is required here.
    scale=1._dp/(real(x%n_rows,dp)*real(x%n_cols,dp));canonical=.true.;max_row=0
    do i=1,x%n_rows
      start=x%indptr(i);finish=x%indptr(i+1)-1;max_row=max(max_row,finish-start+1)
      if(any(x%indices(start+1:finish)<=x%indices(start:finish-1)))canonical=.false.
    end do
    if(.not.canonical)then
      capacity=max(1,2*max_row+1);allocate(keys(capacity),positions(capacity),values(max_row))
    end if
    rows=0;square_rows=0
    do i=1,x%n_rows
      start=x%indptr(i);finish=x%indptr(i+1)-1
      do k=start,finish
        term=x%data(k)*scale;rows(i)=rows(i)+term
      end do
      if(canonical)then
        do k=start,finish
          term=x%data(k)*x%data(k);term=term*scale;square_rows(i)=square_rows(i)+term
        end do
      else
        keys=0;used=0
        do k=start,finish
          slot=modulo(x%indices(k),capacity)+1
          do while(keys(slot)/=0.and.keys(slot)/=x%indices(k))
            slot=modulo(slot,capacity)+1
          end do
          if(keys(slot)==0)then
            used=used+1;keys(slot)=x%indices(k);positions(slot)=used;values(used)=0
          end if
          j=positions(slot);values(j)=values(j)+x%data(k)
        end do
        do j=used,1,-1
          term=values(j)*values(j);term=term*scale;square_rows(i)=square_rows(i)+term
        end do
      end if
    end do
    mean=libsvm_buffered_sum(rows);variance=libsvm_buffered_sum(square_rows)-svm_c_pow(mean,2._dp);gamma=1
    if(variance/=0)gamma=1/(x%n_cols*variance)
    if(present(check_parameter))then
      if(check_parameter)call require(.not.(gamma<0),'SVM derived gamma must be nonnegative')
    end if
    call ieee_set_status(status)
  end function
  real(dp) function sparse_inner(x,i,y,j,distance) result(value)
    type(csr_matrix),intent(in)::x,y
    integer,intent(in)::i,j
    logical,intent(in)::distance
    integer::a,b,ae,be
    value=0;a=x%indptr(i);ae=x%indptr(i+1);b=y%indptr(j);be=y%indptr(j+1)
    do while(a<ae.and.b<be)
      if(x%indices(a)==y%indices(b))then
        if(distance)then
          value=value+(x%data(a)-y%data(b))**2
        else
          value=value+x%data(a)*y%data(b)
        end if
        a=a+1;b=b+1
      else if(x%indices(a)<y%indices(b))then
        if(distance)value=value+x%data(a)**2
        a=a+1
      else
        if(distance)value=value+y%data(b)**2
        b=b+1
      end if
    end do
    if(distance)then
      do while(a<ae)
        value=value+x%data(a)**2;a=a+1
      end do
      do while(b<be)
        value=value+y%data(b)**2;b=b+1
      end do
    end if
  end function
  function svm_sorted(x) result(y)
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::y
    integer::i,a,b,j,k,key,depth,length
    real(dp)::value
    logical::ordered
    y=x;ordered=.true.
    do i=1,x%n_rows
      a=x%indptr(i);b=x%indptr(i+1)-1
      if(any(x%indices(a+1:b)<x%indices(a:b-1)))ordered=.false.
    end do
    if(ordered)return
    ! SciPy csr_sort_indices sorts every row with std::sort when any row is
    ! unordered. Preserve the reference wheel's median/partition tie order.
    do i=1,x%n_rows
      a=x%indptr(i);b=x%indptr(i+1);length=b-a;depth=0
      do while(length>1)
        length=length/2;depth=depth+2
      end do
      call partition_sort(a,b,depth)
      do j=a+1,b-1
        key=y%indices(j);value=y%data(j);k=j
        do while(k>a)
          if(y%indices(k-1)<=key)exit
          y%indices(k)=y%indices(k-1);y%data(k)=y%data(k-1);k=k-1
        end do
        y%indices(k)=key;y%data(k)=value
      end do
    end do
  contains
    subroutine swap(a,b)
      integer,intent(in)::a,b
      integer::key
      real(dp)::value
      key=y%indices(a);y%indices(a)=y%indices(b);y%indices(b)=key
      value=y%data(a);y%data(a)=y%data(b);y%data(b)=value
    end subroutine
    recursive subroutine partition_sort(lo,hi,depth)
      integer,intent(in)::lo,hi,depth
      integer::a,b,c,p,left,right,start,last
      if(hi-lo<=16)return
      if(depth==0)then
        ! Bounded-memory heap fallback for adversarial partition sequences.
        do start=(hi-lo)/2,1,-1
          call sift(start,hi-lo,lo)
        end do
        do last=hi-lo,2,-1
          call swap(lo,lo+last-1);call sift(1,last-1,lo)
        end do
        return
      end if
      a=lo+1;b=lo+(hi-lo)/2;c=hi-1
      if(y%indices(a)<y%indices(b))then
        if(y%indices(b)<y%indices(c))then
          p=b
        else if(y%indices(a)<y%indices(c))then
          p=c
        else
          p=a
        end if
      else
        if(y%indices(a)<y%indices(c))then
          p=a
        else if(y%indices(b)<y%indices(c))then
          p=c
        else
          p=b
        end if
      end if
      call swap(lo,p);left=lo+1;right=hi
      do
        do while(y%indices(left)<y%indices(lo))
          left=left+1
        end do
        right=right-1
        do while(y%indices(lo)<y%indices(right))
          right=right-1
        end do
        if(left>=right)exit
        call swap(left,right);left=left+1
      end do
      call partition_sort(left,hi,depth-1);call partition_sort(lo,left,depth-1)
    end subroutine
    subroutine sift(first,last,base)
      integer,intent(in)::first,last,base
      integer::root,child
      root=first
      do while(2*root<=last)
        child=2*root
        if(child<last)then
          if(y%indices(base+child-1)<=y%indices(base+child))child=child+1
        end if
        if(y%indices(base+root-1)>=y%indices(base+child-1))exit
        call swap(base+root-1,base+child-1);root=child
      end do
    end subroutine
  end function
  function sparse_rows(x,rows) result(y)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::rows(:)
    type(csr_matrix)::y
    integer::i,a,b,offset
    y%n_rows=size(rows);y%n_cols=x%n_cols;allocate(y%indptr(size(rows)+1));y%indptr(1)=1
    do i=1,size(rows)
      y%indptr(i+1)=y%indptr(i)+x%indptr(rows(i)+1)-x%indptr(rows(i))
    end do
    allocate(y%indices(y%indptr(size(rows)+1)-1),y%data(y%indptr(size(rows)+1)-1))
    do i=1,size(rows)
      a=x%indptr(rows(i));b=x%indptr(rows(i)+1)-1;offset=y%indptr(i)
      y%indices(offset:offset+b-a)=x%indices(a:b);y%data(offset:offset+b-a)=x%data(a:b)
    end do
  end function
  function libsvm_dense_gram(x,y,kernel,gamma,coef0,degree,training)result(k)
    ! LIBSVM Kernel::kernel_rbf uses norm/dot training geometry; k_function
    ! uses a BLAS dot of coordinate differences for prediction, including CV.
    real(dp),intent(in)::x(:,:),y(:,:),gamma,coef0
    character(*),intent(in)::kernel
    integer,intent(in)::degree
    logical,intent(in)::training
    real(dp),allocatable::k(:,:)
    real(dp)::dot,distance,difference(size(x,2)),xx(size(x,1)),yy(size(y,1)),base,value
    integer::i,j,power
    type(ieee_status_type)::status
    call require(size(x,2)==size(y,2),'LIBSVM dense kernel feature mismatch')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    allocate(k(size(x,1),size(y,1)))
    if(kernel=='rbf'.and.training)then
      do i=1,size(x,1);xx(i)=kernel_blas_inner_product(x(i,:),x(i,:));end do
      do j=1,size(y,1);yy(j)=kernel_blas_inner_product(y(j,:),y(j,:));end do
    end if
    do j=1,size(y,1)
      do i=1,size(x,1)
        select case(kernel)
        case('linear');k(i,j)=kernel_blas_inner_product(x(i,:),y(j,:))
        case('poly','polynomial')
          base=gamma*kernel_blas_inner_product(x(i,:),y(j,:))+coef0;value=1;power=degree
          do while(power>0)
            if(mod(power,2)==1)value=value*base
            base=base*base;power=power/2
          end do
          k(i,j)=value
        case('sigmoid');k(i,j)=tanh(gamma*kernel_blas_inner_product(x(i,:),y(j,:))+coef0)
        case('rbf')
          if(training)then
            dot=kernel_blas_inner_product(x(i,:),y(j,:));distance=xx(i)+yy(j)-2*dot
          else
            difference=x(i,:)-y(j,:);distance=kernel_blas_inner_product(difference,difference)
          end if
          k(i,j)=exp(-gamma*distance)
        end select
      end do
    end do
    call ieee_set_status(status)
  end function
  function libsvm_sparse_gram(x,y,kernel,gamma,coef0,degree,training)result(k)
    type(csr_matrix),intent(in)::x,y
    character(*),intent(in)::kernel
    real(dp),intent(in)::gamma,coef0
    integer,intent(in)::degree
    logical,intent(in)::training
    real(dp),allocatable::k(:,:)
    real(dp)::dot,distance
    integer::i,j
    allocate(k(x%n_rows,y%n_rows))
    do j=1,y%n_rows
      do i=1,x%n_rows
        dot=sparse_inner(x,i,y,j,.false.)
        select case(kernel)
        case('linear');k(i,j)=dot
        case('poly','polynomial');k(i,j)=(gamma*dot+coef0)**degree
        case('sigmoid');k(i,j)=tanh(gamma*dot+coef0)
        case('rbf')
          if(training)then
            distance=sparse_inner(x,i,x,i,.false.)+sparse_inner(y,j,y,j,.false.)-2*dot
          else
            distance=sparse_inner(x,i,y,j,.true.)
          end if
          k(i,j)=exp(-gamma*distance)
        end select
      end do
    end do
  end function
end module
