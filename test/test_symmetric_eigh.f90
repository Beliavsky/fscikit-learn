program test_symmetric_eigh
  use sklearn_common,only:dp,require
  use sklearn_symmetric_eigh,only:symmetric_eigh
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp)::a(3,3),original(3,3),symmetric(3,3),identity(3,3)
  real(dp),allocatable::values(:),vectors(:,:)
  logical::flags_before(5),flags_after(5),halt_before(5),halt_after(5)
  integer::i
  a=reshape([2._dp,1._dp,0._dp,1._dp,2._dp,0._dp,0._dp,0._dp,-1._dp],[3,3]);symmetric=a
  a(1,3)=99;original=a;identity=0
  do i=1,3;identity(i,i)=1;end do
  call ieee_get_flag(ieee_all,flags_before);call ieee_get_halting_mode(ieee_all,halt_before)
  call symmetric_eigh(a,values,vectors)
  call ieee_get_flag(ieee_all,flags_after);call ieee_get_halting_mode(ieee_all,halt_after)
  call require(all(flags_before.eqv.flags_after).and.all(halt_before.eqv.halt_after),'eigh preserves full IEEE status')
  call require(maxval(abs(values-[-1._dp,1._dp,3._dp]))<1.e-12_dp,'ascending symmetric spectrum')
  call require(maxval(abs(matmul(transpose(vectors),vectors)-identity))<1.e-12_dp,'eigh orthogonal vectors')
  call require(maxval(abs(matmul(vectors*spread(values,1,3),transpose(vectors))-symmetric))<1.e-12_dp, &
    'eigh lower-triangle convention and reconstruction')
  call require(all(a==original),'eigh caller input preservation')
  call symmetric_eigh(reshape([4._dp],[1,1]),values,vectors)
  call require(all(values==[4._dp]).and.all(vectors==1),'eigh singleton workspace')
  print *,'LAPACK EVR ascending spectrum, lower triangle, orthogonality, IEEE, input and singleton: PASS'
end program
