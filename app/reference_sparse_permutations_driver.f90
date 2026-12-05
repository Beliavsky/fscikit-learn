program reference_sparse_permutations_driver
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_active_prefix,csc_from_csr,csr_from_csc
  use sklearn_sparse_permutations,only:inplace_swap_row,inplace_swap_column,inplace_swap_row_csr,inplace_swap_row_csc
  implicit none
  type(csr_matrix)::row,prefix
  type(csc_matrix)::column
  real(dp),allocatable::dense(:,:),data(:)
  integer,allocatable::indptr(:),indices(:)
  integer::u,v,format,n,p,slots,steps,step,operation,m,k,outer
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)format,n,p,slots,steps
  outer=n;if(format==1)outer=p
  allocate(indptr(outer+1),indices(slots),data(slots));read(u,*)indptr
  if(slots>0)then
    read(u,*)indices;read(u,*)data
  end if
  if(format==0)then
    row%n_rows=n;row%n_cols=p;row%indptr=indptr;row%indices=indices;row%data=data
  else
    call require(format==1,'unknown compressed sparse format')
    column%n_rows=n;column%n_cols=p;column%indptr=indptr;column%indices=indices;column%data=data
  end if
  call emit()
  do step=1,steps
    read(u,*)operation,m,k
    select case(operation)
    case(1)
      if(format==0)then
        call inplace_swap_row(row,m,k)
      else
        call inplace_swap_row(column,m,k)
      end if
    case(2)
      if(format==0)then
        call inplace_swap_column(row,m,k)
      else
        call inplace_swap_column(column,m,k)
      end if
    case(3)
      call require(format==0,'specialized CSR row swap requires CSR')
      call inplace_swap_row_csr(row,m,k)
    case(4)
      call require(format==1,'specialized CSC row swap requires CSC')
      call inplace_swap_row_csc(column,m,k)
    case(5)
      if(format==0)then
        column=csc_from_csr(row);format=1
      else
        row=csr_from_csc(column);format=0
      end if
    case default
      call require(.false.,'unknown sparse permutation operation')
    end select
    call emit()
  end do
contains
  subroutine emit()
    if(format==0)then
      prefix=csr_active_prefix(row);dense=prefix%to_dense()
      write(v,*)format,n,p,size(row%data),row%nnz()
      write(v,*)row%indptr;write(v,*)row%indices
      write(v,'(*(es26.17e3,1x))')row%data
    else
      dense=column%to_dense()
      write(v,*)format,n,p,size(column%data),column%nnz()
      write(v,*)column%indptr;write(v,*)column%indices
      write(v,'(*(es26.17e3,1x))')column%data
    end if
    write(v,'(*(es26.17e3,1x))')dense
    flush(v)
  end subroutine
end program
