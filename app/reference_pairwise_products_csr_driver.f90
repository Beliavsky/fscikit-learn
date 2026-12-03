program reference_pairwise_products_csr_driver
  use sklearn_metrics,only:linear_kernel,cosine_similarity,linear_kernel_csr,cosine_similarity_csr
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_exceptions
  implicit none
  type(csr_matrix),target::x,y,z
  real(dp),allocatable,target::a(:,:),b(:,:),d(:,:)
  logical::before(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all)),sparse
  integer::count,i,ident,storage,metric,output
  read(*,*)count
  do i=1,count
    read(*,*)ident,storage,metric,output;call read_csr(x);call read_csr(y)
    if(storage==1.or.storage==4)b=y%to_dense()
    if(storage==2.or.storage==4.or.storage==5.or.storage==7)a=x%to_dense()
    sparse=output==0.and.any(storage==[0,3,6])
    call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,mod(ident,2)==0)
    call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,modes)
    if(sparse)then
      if(metric==1)then
        select case(storage)
        case(0);z=linear_kernel_csr(x,y)
        case(3);z=linear_kernel_csr(x)
        case(6);z=linear_kernel_csr(x,x)
        end select
      else
        select case(storage)
        case(0);z=cosine_similarity_csr(x,y)
        case(3);z=cosine_similarity_csr(x)
        case(6);z=cosine_similarity_csr(x,x)
        end select
      end if
    else
      if(metric==1)then
        select case(storage)
        case(0);d=linear_kernel(x,y,dense_output=output==1)
        case(1);d=linear_kernel(x,b,dense_output=output==1)
        case(2);d=linear_kernel(a,y,dense_output=output==1)
        case(3);d=linear_kernel(x,dense_output=output==1)
        case(4);d=linear_kernel(a,b,dense_output=output==1)
        case(5);d=linear_kernel(a,dense_output=output==1)
        case(6);d=linear_kernel(x,x,dense_output=output==1)
        case(7);d=linear_kernel(a,a,dense_output=output==1)
        end select
      else
        select case(storage)
        case(0);d=cosine_similarity(x,y,dense_output=output==1)
        case(1);d=cosine_similarity(x,b,dense_output=output==1)
        case(2);d=cosine_similarity(a,y,dense_output=output==1)
        case(3);d=cosine_similarity(x,dense_output=output==1)
        case(4);d=cosine_similarity(a,b,dense_output=output==1)
        case(5);d=cosine_similarity(a,dense_output=output==1)
        case(6);d=cosine_similarity(x,x,dense_output=output==1)
        case(7);d=cosine_similarity(a,a,dense_output=output==1)
        end select
      end if
    end if
    call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
    call require(all(before.eqv.after).and.all(modes.eqv.new_modes),'linear/cosine IEEE state changed')
    print *,'case',ident;print *,'format',merge(1,0,sparse)
    if(sparse)then
      print *,'shape',z%n_rows,z%n_cols
      print *,'ptr',z%indptr;print *,'idx',z%indices;print *,'data',z%data
    else
      print *,'shape',shape(d);print *,'dense',d
    end if
    call emit('x',x);call emit('y',y)
  end do
contains
  subroutine read_csr(z)
    type(csr_matrix),intent(out)::z
    integer::nnz
    read(*,*)z%n_rows,z%n_cols,nnz
    allocate(z%indptr(z%n_rows+1),z%indices(nnz),z%data(nnz))
    read(*,*)z%indptr;read(*,*)z%indices;read(*,*)z%data
  end subroutine
  subroutine emit(name,z)
    character(*),intent(in)::name
    type(csr_matrix),intent(in)::z
    print *,name//'_ptr',z%indptr;print *,name//'_idx',z%indices;print *,name//'_data',z%data
  end subroutine
end program
