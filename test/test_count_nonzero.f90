program test_count_nonzero
  use sklearn_sparse_counts,only:count_nonzero
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
  use,intrinsic::ieee_exceptions
  implicit none
  type(csr_matrix)::x
  class(*),allocatable::scalar,out(:)
  real(dp)::nan,inf,w(4)
  type(ieee_status_type)::status
  logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
  nan=ieee_value(0._dp,ieee_quiet_nan);inf=ieee_value(0._dp,ieee_positive_inf)
  x=csr_from_arrays(2,3,[1,3,4],[2,2,1],[0._dp,nan,inf])
  call count_nonzero(x,scalar)
  select type(scalar)
  type is(integer(int64));call require(scalar==3,'counts all stored data including zeros and NaNs')
  class default;error stop 'total count dtype'
  end select
  call count_nonzero(x,out,axis=0)
  select type(out)
  type is(integer(int64));call require(all(out==[1_int64,2_int64,0_int64]),'column duplicate counts')
  class default;error stop 'unweighted column dtype'
  end select
  call count_nonzero(x,out,axis=-1,sample_weight=[huge(0),1])
  select type(out)
  type is(integer);call require(all(out==[-2,1]),'integer row wrap')
  class default;error stop 'integer row dtype'
  end select
  call count_nonzero(x,scalar,sample_weight=[huge(0_int64),huge(0_int64)])
  select type(scalar)
  type is(integer(int64));call require(scalar==huge(0_int64)-2,'integer dot wrap')
  class default;error stop 'integer total dtype'
  end select
  w=[2._dp,99._dp,3._dp,99._dp];call count_nonzero(x,scalar,w(1:4:2))
  select type(scalar)
  type is(real(dp));call require(scalar==7,'positive-stride weighted total')
  class default;error stop 'weighted total dtype'
  end select
  call count_nonzero(x,out,axis=1,sample_weight=[cmplx(1._dp,2._dp,dp)])
  select type(out)
  type is(complex(dp));call require(all(out==[cmplx(2._dp,4._dp,dp),cmplx(1._dp,2._dp,dp)]),'complex row broadcast')
  class default;error stop 'complex row dtype'
  end select
  x=csr_from_arrays(2,3,[1,1,1],[integer::],[real(dp)::])
  call count_nonzero(x,out,axis=0,sample_weight=[cmplx(1._dp,2._dp,dp),cmplx(3._dp,4._dp,dp)])
  select type(out)
  type is(integer(int64));call require(all(out==0),'empty weighted bincount returns int64 even with complex weights')
  class default;error stop 'empty weighted column dtype'
  end select
  x=csr_from_arrays(1,1,[1,4],[1,1,1],[0._dp,0._dp,0._dp])
  call count_nonzero(x,out,axis=1,sample_weight=[1,2,3])
  select type(out)
  type is(integer);call require(all(out==[3,6,9]),'single-row broadcast follows weight length')
  class default;error stop 'broadcast row dtype'
  end select
  call count_nonzero(x,out,axis=1,sample_weight=[real(dp)::])
  select type(out)
  type is(real(dp));call require(size(out)==0,'single-row empty weight broadcast')
  class default;error stop 'empty broadcast row dtype'
  end select
  x=csr_from_arrays(4,1,[1,4,4,7,7],[1,1,1,1,1,1],[0._dp,0._dp,0._dp,0._dp,0._dp,0._dp])
  block
    real(dp)::factors(8)
    factors=0;factors(1)=5.490647809269893e-27_dp;factors(5)=-2.351725106798703e-27_dp
    call count_nonzero(x,scalar,factors(1:8:2))
    select type(scalar)
    type is(real(dp))
      call require(transfer(scalar,0_int64)==int(z'3A875095FBB1825E',int64),'strided fused-pair reduction')
    class default;error stop 'fused reduction dtype'
    end select
  end block
  x=csr_from_arrays(2,3,[1,1,1],[integer::],[real(dp)::])
  call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  call count_nonzero(x,scalar,sample_weight=[inf,nan])
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'complete IEEE state restored')
  select type(scalar)
  type is(real(dp));call require(ieee_is_nan(scalar),'zero row counts times nonfinite weights')
  class default;error stop 'nonfinite total dtype'
  end select
  call ieee_set_status(status)
  print *,'stored counts, dtype promotion, modular products, complex weights, views and IEEE: PASS'
end program
