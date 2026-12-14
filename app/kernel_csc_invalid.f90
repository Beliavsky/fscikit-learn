program kernel_csc_invalid
  use sklearn_common,only:dp
  use sklearn_kernel_approximation,only:rbf_sampler,nystroem,additive_chi2_sampler
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use sklearn_sparse,only:csr_matrix
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(rbf_sampler)::r
  type(nystroem)::ny
  type(additive_chi2_sampler)::a
  type(csc_matrix)::x
  type(csr_matrix)::out
  real(dp),allocatable::z(:,:)
  integer::kind,mode
  character(32)::arg
  call get_command_argument(1,arg);read(arg,*)kind
  call get_command_argument(2,arg);read(arg,*)mode
  r%n_components=1;ny%n_components=1
  x=csc_from_dense(reshape([1._dp,2._dp,3._dp,4._dp],[2,2]))
  call r%fit(x);call ny%fit(x);call a%fit(x)
  select case(mode)
  case(0);x%data(1)=ieee_value(0._dp,ieee_quiet_nan)
  case(1);x%data(1)=ieee_value(0._dp,ieee_positive_inf)
  case(2);x%data(1)=-1
  case(3);x%indptr(1)=0
  case(4);x%indices(1)=3
  case(5);x=csc_from_dense(reshape([1._dp,2._dp],[2,1]))
  case(6);x=csc_from_dense(reshape([real(dp)::],[0,2]))
  case(7);ny%kernel='precomputed'
  end select
  select case(kind)
  case(0)
    if(mode==1.or.mode==5)then
      z=r%transform(x)
    else
      call r%fit(x)
    end if
  case(1)
    if(mode==1.or.mode==5)then
      z=ny%transform(x)
    else
      call ny%fit(x)
    end if
  case(2)
    if(mode==1.or.mode==5)then
      out=a%transform(x)
    else
      call a%fit(x)
    end if
  end select
  error stop 'invalid CSC kernel input accepted'
end program
