program test_nystroem_lapack
  use sklearn,only:dp,nystroem
  use sklearn_common,only:require
  implicit none
  type(nystroem)::model
  real(dp)::a(4,4),diagonal(4),expected(4),scale,identity(4,4)
  real(dp),allocatable::z(:,:),gram(:,:),normalized(:,:)
  integer::i,j,mode
  do mode=1,3
    select case(mode)
    case(1);diagonal=[-4._dp,9._dp,2._dp,1.e-14_dp]
    case(2);diagonal=[1.e250_dp,1.e-250_dp,-2._dp,0._dp]
    case(3);diagonal=0
    end select
    a=0
    do i=1,4;a(i,i)=diagonal(i);end do
    model=nystroem();model%n_components=9;model%kernel='precomputed';model%random_state=42
    z=model%fit_transform(a)
    call require(all(shape(z)==[4,4]),'Nystroem clips landmark count')
    do i=1,4
      j=model%component_indices_(i);expected(i)=1/sqrt(max(abs(diagonal(j)),1.e-12_dp))
      if(diagonal(j)<0)expected(i)=-expected(i)
    end do
    if(mode==1)then
      ! Precomputed landmarks permute rows only, as in sklearn.
      do i=1,4
        j=model%component_indices_(i)
        call require(abs(model%normalization_(i,j)-expected(i))<=1.e-12_dp*max(1._dp,abs(expected(i))), &
          'signed/cutoff row-permuted normalization')
      end do
    end if
    normalized=model%normalization_
    do i=1,4;normalized(i,:)=normalized(i,:)/abs(expected(i));end do
    identity=0;do i=1,4;identity(i,i)=1;end do
    call require(maxval(abs(matmul(normalized,transpose(normalized))-identity))<1.e-11_dp, &
      'normalization row Gram follows inverse floored absolute spectrum')
    gram=matmul(z,transpose(z))
    do i=1,4
      scale=abs(diagonal(i));if(scale<1.e-12_dp)scale=diagonal(i)**2/1.e-12_dp
      call require(abs(gram(i,i)-scale)<=1.e-11_dp*max(1._dp,scale), &
        'landmark transformed Gram follows absolute spectrum and cutoff')
    end do
  end do
  print *,'Nystroem signed, singular, cutoff and extreme-scale LAPACK normalization: PASS'
end program
