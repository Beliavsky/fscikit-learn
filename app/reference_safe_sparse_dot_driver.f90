program reference_safe_sparse_dot_driver
  use sklearn_sparse_dot,only:safe_sparse_dot
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  integer::ar,br,ak,bk,output,ad(3),bd(3)
  real(dp),allocatable::a(:,:,:),b(:,:,:),r1(:),r2(:,:),r3(:,:,:),r4(:,:,:,:)
  real(dp)::r0
  type(csr_matrix)::sa,sb,sc
  read(*,*)ar,br,ak,bk,output
  read(*,*)ad;read(*,*)bd
  if(ak==0)then
    allocate(a(ad(1),ad(2),ad(3)));read(*,*)a
  else
    call read_csr(sa,ad)
  end if
  if(bk==0)then
    allocate(b(bd(1),bd(2),bd(3)));read(*,*)b
  else
    call read_csr(sb,bd)
  end if
  if(ak==1.and.bk==1)then
    if(output==1)then
      call safe_sparse_dot(sa,sb,sc)
      print *,'S',sc%n_rows,sc%n_cols,sc%nnz()
      print *,sc%indptr-1;print *,sc%indices-1
      write(*,'(*(ES26.17E3,1X))')sc%data
    else
      call safe_sparse_dot(sa,sb,r2);call dump(r2)
    end if
  else if(ak==1)then
    select case(br)
    case(1);call safe_sparse_dot(sa,b(:,1,1),r1);call dump(r1)
    case(2);call safe_sparse_dot(sa,b(:,:,1),r2);call dump(r2)
    case(3);call safe_sparse_dot(sa,b,r3);call dump(r3)
    end select
  else if(bk==1)then
    select case(ar)
    case(1);call safe_sparse_dot(a(:,1,1),sb,r1);call dump(r1)
    case(2);call safe_sparse_dot(a(:,:,1),sb,r2);call dump(r2)
    case(3);call safe_sparse_dot(a,sb,r3);call dump(r3)
    end select
  else
    select case(10*ar+br)
    case(11);call safe_sparse_dot(a(:,1,1),b(:,1,1),r0);call dump(r0)
    case(12);call safe_sparse_dot(a(:,1,1),b(:,:,1),r1);call dump(r1)
    case(13);call safe_sparse_dot(a(:,1,1),b,r2);call dump(r2)
    case(21);call safe_sparse_dot(a(:,:,1),b(:,1,1),r1);call dump(r1)
    case(22);call safe_sparse_dot(a(:,:,1),b(:,:,1),r2);call dump(r2)
    case(23);call safe_sparse_dot(a(:,:,1),b,r3);call dump(r3)
    case(31);call safe_sparse_dot(a,b(:,1,1),r2);call dump(r2)
    case(32);call safe_sparse_dot(a,b(:,:,1),r3);call dump(r3)
    case(33);call safe_sparse_dot(a,b,r4);call dump(r4)
    end select
  end if
contains
  subroutine read_csr(x,dims)
    type(csr_matrix),intent(out)::x
    integer,intent(in)::dims(3)
    integer::nnz
    integer,allocatable::ptr(:),cols(:)
    real(dp),allocatable::data(:)
    read(*,*)nnz;allocate(ptr(dims(1)+1),cols(nnz),data(nnz))
    read(*,*)ptr;read(*,*)cols;read(*,*)data
    x=csr_from_arrays(dims(1),dims(2),ptr,cols,data)
  end subroutine
  subroutine dump(x)
    real(dp),intent(in)::x(..)
    select rank(x)
    rank(0)
      print *,'D',0
      write(*,'(*(ES26.17E3,1X))')x
    rank(1)
      print *,'D',1,shape(x)
      write(*,'(*(ES26.17E3,1X))')reshape(x,[size(x)])
    rank(2)
      print *,'D',2,shape(x)
      write(*,'(*(ES26.17E3,1X))')reshape(x,[size(x)])
    rank(3)
      print *,'D',3,shape(x)
      write(*,'(*(ES26.17E3,1X))')reshape(x,[size(x)])
    rank(4)
      print *,'D',4,shape(x)
      write(*,'(*(ES26.17E3,1X))')reshape(x,[size(x)])
    end select
  end subroutine
end program
