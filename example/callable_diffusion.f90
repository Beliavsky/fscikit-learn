program callable_diffusion
  use sklearn,only:dp,label_spreading,diffusion_affinity
  implicit none
  type(label_spreading)::model
  real(dp)::x(6,1),query(3,1)
  real(dp),allocatable::probability(:,:)
  x(:,1)=[0._dp,1._dp,2._dp,8._dp,9._dp,10._dp]
  query(:,1)=[.5_dp,5._dp,9.5_dp]
  model%kernel='callable';model%kernel_function=>affinity
  call model%fit(x,[-7,-1,-1,11,-1,-1])
  probability=model%predict_proba(query)
  print '(a,3f12.7)','Callable diffusion first-class probabilities:',probability(:,1)
contains
  function affinity(left,right)result(result)
    real(dp),intent(in)::left(:,:),right(:,:)
    type(diffusion_affinity)::result
    integer::i,j
    allocate(result%dense(size(left,1),size(right,1)))
    do i=1,size(left,1)
      do j=1,size(right,1)
        result%dense(i,j)=exp(-.4_dp*sum((left(i,:)-right(j,:))**2))
      end do
    end do
  end function
end program
