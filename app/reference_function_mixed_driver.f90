program reference_function_mixed_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use sklearn_function_transformer,only:function_transformer
  implicit none
  type(function_transformer)::model
  type(csr_matrix)::x,q,zs
  real(dp),allocatable::xd(:,:),qd(:,:),zd(:,:),data(:)
  integer,allocatable::pointer(:),columns(:)
  integer::n,p,m,nz,nq,input_storage,forward_storage,inverse_storage,bits,checking,validation,acceptance,operation,mode,store
  integer::ios,calls(2),rows(2),fs,is,output_storage
  do
    read(*,*,iostat=ios)n,p,m,nz,nq,input_storage,forward_storage,inverse_storage,bits,checking,validation,acceptance,operation,mode,store
    if(ios<0)exit
    if(ios/=0)error stop 'invalid mixed function header'
    allocate(pointer(n+1),columns(nz),data(nz));read(*,*)pointer;read(*,*)columns;read(*,*)data
    x=csr_from_arrays(n,p,pointer,columns,data);deallocate(pointer,columns,data)
    allocate(pointer(m+1),columns(nq),data(nq));read(*,*)pointer;read(*,*)columns;read(*,*)data
    q=csr_from_arrays(m,p,pointer,columns,data);deallocate(pointer,columns,data)
    xd=x%to_dense();qd=q%to_dense();calls=0;rows=0
    model=function_transformer();model%validate=validation/=0;model%accept_sparse=acceptance/=0;model%check_inverse=checking/=0
    fs=input_storage;if(btest(bits,0))fs=forward_storage
    is=fs;if(btest(bits,1))is=inverse_storage
    if(btest(bits,0))then
      if(input_storage==0.and.fs==0)model%func=>forward_dd
      if(input_storage==0.and.fs==1)model%func_dense_to_csr=>forward_ds
      if(input_storage==1.and.fs==0)model%func_csr_to_dense=>forward_sd
      if(input_storage==1.and.fs==1)model%func_csr=>forward_ss
    end if
    if(btest(bits,1))then
      if(fs==0.and.is==0)model%inverse_func=>inverse_dd
      if(fs==0.and.is==1)model%inverse_func_dense_to_csr=>inverse_ds
      if(fs==1.and.is==0)model%inverse_func_csr_to_dense=>inverse_sd
      if(fs==1.and.is==1)model%inverse_func_csr=>inverse_ss
    end if
    if(input_storage==0)then
      call model%fit(xd)
    else
      call model%fit(x)
    end if
    output_storage=fs
    if(operation==2)then
      output_storage=is
      if(fs==0.and.is==0)zd=model%inverse_transform(qd)
      if(fs==0.and.is==1)zs=model%inverse_to_csr(qd)
      if(fs==1.and.is==0)zd=model%inverse_to_dense(q)
      if(fs==1.and.is==1)zs=model%inverse_transform(q)
    else
      if(operation==0)then
        if(input_storage==0.and.fs==0)zd=model%transform(xd)
        if(input_storage==0.and.fs==1)zs=model%transform_to_csr(xd)
        if(input_storage==1.and.fs==0)zd=model%transform_to_dense(x)
        if(input_storage==1.and.fs==1)zs=model%transform(x)
      else
        if(input_storage==0.and.fs==0)zd=model%transform(qd)
        if(input_storage==0.and.fs==1)zs=model%transform_to_csr(qd)
        if(input_storage==1.and.fs==0)zd=model%transform_to_dense(q)
        if(input_storage==1.and.fs==1)zs=model%transform(q)
      end if
    end if
    write(*,'(*(i0,1x))')model%n_features_in_,merge(1,0,model%inverse_checked_),merge(1,0,model%inverse_consistent_)
    if(output_storage==0)then
      write(*,'(*(i0,1x))')0,shape(zd),-1
      write(*,'(a)')'';write(*,'(a)')''
      write(*,'(*(es25.17e3,1x))')reshape(transpose(zd),[size(zd)])
    else
      write(*,'(*(i0,1x))')1,zs%n_rows,zs%n_cols,zs%nnz()
      write(*,'(*(i0,1x))')zs%indptr;write(*,'(*(i0,1x))')zs%indices
      write(*,'(*(es25.17e3,1x))')zs%data
    end if
    write(*,'(*(i0,1x))')calls,rows
  end do
contains
  function pack_dense(a)result(b)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::b
    integer::i,first,last
    b=csr_from_dense(a,store_zeros=store/=0)
    if(store/=0)then
      do i=1,b%n_rows
        first=b%indptr(i);last=b%indptr(i+1)-1
        b%data(first:last)=b%data(last:first:-1)
        b%indices(first:last)=b%indices(last:first:-1)
      end do
    end if
  end function
  function forward_dd(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    calls(1)=calls(1)+1;rows(1)=rows(1)+size(a,1);b=2*a
  end function
  function forward_ds(a)result(b)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::b
    b=pack_dense(forward_dd(a))
  end function
  function forward_sd(a)result(b)
    type(csr_matrix),intent(in)::a
    real(dp),allocatable::b(:,:)
    b=forward_dd(a%to_dense())
  end function
  function forward_ss(a)result(b)
    type(csr_matrix),intent(in)::a
    type(csr_matrix)::b
    calls(1)=calls(1)+1;rows(1)=rows(1)+a%n_rows;b=a;b%data=2*a%data
  end function
  function inverse_dd(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    calls(2)=calls(2)+1;rows(2)=rows(2)+size(a,1)
    if(mode==2)then
      allocate(b(size(a,1),size(a,2)+1));b=0;b(:,:size(a,2))=a/2
    else
      b=a/real(2+mode,dp)
    end if
  end function
  function inverse_ds(a)result(b)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::b
    b=pack_dense(inverse_dd(a))
  end function
  function inverse_sd(a)result(b)
    type(csr_matrix),intent(in)::a
    real(dp),allocatable::b(:,:)
    b=inverse_dd(a%to_dense())
  end function
  function inverse_ss(a)result(b)
    type(csr_matrix),intent(in)::a
    type(csr_matrix)::b
    calls(2)=calls(2)+1;rows(2)=rows(2)+a%n_rows;b=a
    if(mode==2)then
      b%data=a%data/2;b%n_cols=a%n_cols+1
    else
      b%data=a%data/real(2+mode,dp)
    end if
  end function
end program
