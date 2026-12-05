program reference_csc_dot_driver
  use sklearn_sparse_dot,only:safe_sparse_dot
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_csc,only:csc_matrix
  implicit none
  integer::u,v,ar,br,ak,bk,output,ad(3),bd(3)
  real(dp),allocatable::a(:,:,:),b(:,:,:),r1(:),r2(:,:),r3(:,:,:),r4(:,:,:,:)
  real(dp)::r0
  type(csr_matrix)::sa,sb,sc
  type(csc_matrix)::ca,cb,cc
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)ar,br,ak,bk,output
  read(u,*)ad;read(u,*)bd
  if(ak==0)then
    allocate(a(ad(1),ad(2),ad(3)));read(u,*)a
  else
    if(ak==1)then
      call read_csr(sa,ad)
    else
      call read_csc(ca,ad)
    end if
  end if
  if(bk==0)then
    allocate(b(bd(1),bd(2),bd(3)));read(u,*)b
  else
    if(bk==1)then
      call read_csr(sb,bd)
    else
      call read_csc(cb,bd)
    end if
  end if
  if(ak>0.and.bk>0)then
    select case(10*ak+bk)
    case(11)
      if(output==1)then
        call safe_sparse_dot(sa,sb,sc)
        call emit_sparse(sc,'R')
      else
        call safe_sparse_dot(sa,sb,r2);call dump(r2)
      end if
    case(12)
      if(output==1)then
        call safe_sparse_dot(sa,cb,sc)
        call emit_sparse(sc,'R')
      else
        call safe_sparse_dot(sa,cb,r2);call dump(r2)
      end if
    case(21)
      if(output==1)then
        call safe_sparse_dot(ca,sb,cc)
        call emit_sparse(cc,'R')
      else
        call safe_sparse_dot(ca,sb,r2);call dump(r2)
      end if
    case(22)
      if(output==1)then
        call safe_sparse_dot(ca,cb,cc)
        call emit_sparse(cc,'R')
      else
        call safe_sparse_dot(ca,cb,r2);call dump(r2)
      end if
    end select
  else if(ak>0)then
    if(ak==1)then
      select case(br)
      case(1);call safe_sparse_dot(sa,b(:,1,1),r1);call dump(r1)
      case(2);call safe_sparse_dot(sa,b(:,:,1),r2);call dump(r2)
      case(3);call safe_sparse_dot(sa,b,r3);call dump(r3)
      end select
    else if(ak==2)then
      select case(br)
      case(1);call safe_sparse_dot(ca,b(:,1,1),r1);call dump(r1)
      case(2);call safe_sparse_dot(ca,b(:,:,1),r2);call dump(r2)
      case(3);call safe_sparse_dot(ca,b,r3);call dump(r3)
      end select
    end if
  else
    if(bk==1)then
      select case(ar)
      case(1);call safe_sparse_dot(a(:,1,1),sb,r1);call dump(r1)
      case(2);call safe_sparse_dot(a(:,:,1),sb,r2);call dump(r2)
      case(3);call safe_sparse_dot(a,sb,r3);call dump(r3)
      end select
    else if(bk==2)then
      select case(ar)
      case(1);call safe_sparse_dot(a(:,1,1),cb,r1);call dump(r1)
      case(2);call safe_sparse_dot(a(:,:,1),cb,r2);call dump(r2)
      case(3);call safe_sparse_dot(a,cb,r3);call dump(r3)
      end select
    end if
  end if
  if(ak==1)call emit_sparse(sa,'A')
  if(ak==2)call emit_sparse(ca,'A')
  if(bk==1)call emit_sparse(sb,'B')
  if(bk==2)call emit_sparse(cb,'B')

contains
  subroutine read_csc(x,dims)
    type(csc_matrix),intent(out)::x
    integer,intent(in)::dims(3)
    integer::slots
    read(u,*)slots;x%n_rows=dims(1);x%n_cols=dims(2)
    allocate(x%indptr(dims(2)+1),x%indices(slots),x%data(slots))
    read(u,*)x%indptr;read(u,*)x%indices;read(u,*)x%data
  end subroutine
  subroutine emit_sparse(x,label)
    class(*),intent(in)::x
    character(1),intent(in)::label
    select type(x)
    type is(csr_matrix)
      write(v,*)label,' CSR ',x%n_rows,x%n_cols,size(x%data),x%nnz()
      write(v,*)x%indptr-1;write(v,*)x%indices-1
      write(v,'(*(ES26.17E3,1X))')x%data
    type is(csc_matrix)
      write(v,*)label,' CSC ',x%n_rows,x%n_cols,size(x%data),x%nnz()
      write(v,*)x%indptr-1;write(v,*)x%indices-1
      write(v,'(*(ES26.17E3,1X))')x%data
    end select
  end subroutine
  subroutine read_csr(x,dims)
    type(csr_matrix),intent(out)::x
    integer,intent(in)::dims(3)
    integer::nnz
    integer,allocatable::ptr(:),cols(:)
    real(dp),allocatable::data(:)
    read(u,*)nnz;allocate(ptr(dims(1)+1),cols(nnz),data(nnz))
    read(u,*)ptr;read(u,*)cols;read(u,*)data
    x=csr_from_arrays(dims(1),dims(2),ptr,cols,data)
  end subroutine
  subroutine dump(x)
    real(dp),intent(in)::x(..)
    select rank(x)
    rank(0)
      write(v,*)'D',0
      write(v,'(*(ES26.17E3,1X))')x
    rank(1)
      write(v,*)'D',1,shape(x)
      write(v,'(*(ES26.17E3,1X))')reshape(x,[size(x)])
    rank(2)
      write(v,*)'D',2,shape(x)
      write(v,'(*(ES26.17E3,1X))')reshape(x,[size(x)])
    rank(3)
      write(v,*)'D',3,shape(x)
      write(v,'(*(ES26.17E3,1X))')reshape(x,[size(x)])
    rank(4)
      write(v,*)'D',4,shape(x)
      write(v,'(*(ES26.17E3,1X))')reshape(x,[size(x)])
    end select
  end subroutine
end program
