program reference_function_csr_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_function_transformer,only:function_transformer
  use sklearn_feature_extraction,only:feature_string
  implicit none
  type(function_transformer)::model
  type(csr_matrix)::x,q,z
  type(feature_string),allocatable::names(:)
  integer,allocatable::pointer(:),columns(:)
  real(dp),allocatable::data(:)
  integer::n,p,m,nz,nq,mode,bits,validation,acceptance,checking,operation,naming,ios,i,j,k,e,calls(2),rows(2)
  do
    read(*,*,iostat=ios)n,p,m,nz,nq,mode,bits,validation,acceptance,checking,operation,naming
    if(ios<0)exit
    if(ios/=0)error stop 'invalid sparse function header'
    allocate(pointer(n+1),columns(nz),data(nz));read(*,*)pointer;read(*,*)columns;read(*,*)data
    x=csr_from_arrays(n,p,pointer,columns,data);deallocate(pointer,columns,data)
    allocate(pointer(m+1),columns(nq),data(nq));read(*,*)pointer;read(*,*)columns;read(*,*)data
    q=csr_from_arrays(m,p,pointer,columns,data);deallocate(pointer,columns,data)
    model=function_transformer();model%validate=validation/=0;model%accept_sparse=acceptance/=0
    model%check_inverse=checking/=0;calls=0;rows=0
    if(btest(bits,0))model%func_csr=>forward
    if(btest(bits,1))model%inverse_func_csr=>inverse
    if(naming==1)model%feature_names_out='one-to-one'
    if(operation==0)then
      z=model%fit_transform(x)
    else
      call model%fit(x)
      if(operation==1)then
        z=model%transform(q)
      else
        z=model%inverse_transform(q)
      end if
    end if
    write(*,'(*(i0,1x))')model%n_features_in_,merge(1,0,model%inverse_checked_),merge(1,0,model%inverse_consistent_)
    write(*,'(*(i0,1x))')z%n_rows,z%n_cols,z%nnz()
    write(*,'(*(i0,1x))')z%indptr
    write(*,'(*(i0,1x))')z%indices
    write(*,'(*(es25.17e3,1x))')z%data
    write(*,'(*(i0,1x))')calls,rows
    if(naming==1)then
      names=model%get_feature_names_out()
      write(*,'(i0)')size(names)
      do i=1,size(names);write(*,'(a)')names(i)%text;end do
    else
      write(*,'(i0)')0
    end if
  end do
contains
  function forward(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    integer,allocatable::ptr(:),col(:)
    real(dp),allocatable::value(:)
    integer::i,j,first,last,destination
    calls(1)=calls(1)+1;rows(1)=rows(1)+input%n_rows;output=input
    select case(mode)
    case(1,3);output%data=2*input%data
    case(2);output%data=input%data**2
    case(4)
      allocate(ptr(input%n_rows+1),col(input%nnz()),value(input%nnz()));destination=1;ptr(1)=1
      do i=1,input%n_rows
        do j=input%indptr(i),input%indptr(i+1)-1
          if(input%data(j)==0)cycle
          col(destination)=input%indices(j);value(destination)=input%data(j);destination=destination+1
        end do
        ptr(i+1)=destination
      end do
      output=csr_from_arrays(input%n_rows,input%n_cols,ptr,col(:destination-1),value(:destination-1))
    case(5)
      do i=1,input%n_rows
        first=input%indptr(i);last=input%indptr(i+1)-1
        output%indices(first:last)=input%indices(last:first:-1);output%data(first:last)=input%data(last:first:-1)
      end do
    case(7)
      output=csr_from_arrays(input%n_rows,input%n_cols,spread(1,1,input%n_rows+1),[integer::],[real(dp)::])
    end select
  end function
  function inverse(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    calls(2)=calls(2)+1;rows(2)=rows(2)+input%n_rows;output=input
    select case(mode)
    case(1);output%data=input%data/2
    case(2);output%data=sqrt(input%data)
    case(3);output%data=input%data/3
    case(6);output%n_cols=input%n_cols+2
    end select
  end function
end program
