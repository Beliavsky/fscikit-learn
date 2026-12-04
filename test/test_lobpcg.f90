program test_lobpcg
  use sklearn_common,only:dp,require
  use sklearn_lobpcg,only:lobpcg_standard
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(legacy_random_state)::rng
  real(dp)::a(80,80),initial(80,3),small(4,4),start(4,2)
  real(dp),allocatable::values(:),vectors(:,:),residuals(:),gram(:,:)
  integer::i,j,info,iterations
  call rng%seed(7);a=0
  do i=1,80
    a(i,i)=real(i,dp)
    do j=1,3
      initial(i,j)=rng%normal()
    end do
  end do
  call lobpcg_standard(a,initial,values,vectors,1.e-9_dp,500,info,residuals,iterations)
  call require(info==0.and.iterations>0,'LOBPCG converges using block iterations')
  call require(maxval(abs(values-[1._dp,2._dp,3._dp]))<1.e-10_dp,'LOBPCG independent diagonal eigenvalues')
  call require(maxval(residuals)<1.e-9_dp,'LOBPCG true eigenpair residuals')
  gram=matmul(transpose(vectors),vectors)
  do i=1,3
    gram(i,i)=gram(i,i)-1
  end do
  call require(maxval(abs(gram))<1.e-12_dp,'LOBPCG output orthonormality')
  call lobpcg_standard(a,initial,values,vectors,1.e-12_dp,0,info,residuals,iterations)
  call require(info==1.and.maxval(residuals)>1.e-12_dp,'LOBPCG reports unconverged best iterate honestly')
  small=0;start=1
  do i=1,4
    small(i,i)=real(i,dp)
  end do
  call lobpcg_standard(small,start,values,vectors,1.e-12_dp,20,info,residuals,iterations)
  call require(info==0.and.maxval(abs(values-[1._dp,2._dp]))<1.e-12_dp,'LOBPCG Source small dense fallback')
  print *,'Source standard LOBPCG iterations, best state and dense fallback: PASS'
end program
