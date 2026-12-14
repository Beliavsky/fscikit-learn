program reference_ridge_preprocess
  use sklearn_common,only:dp
  use sklearn_ridge_preprocess,only:ridge_target_mean,ridge_dense_means
  use sklearn_ridge_sparse_moments,only:ridge_numpy_sum
  implicit none
  real(dp),allocatable::x(:,:),y(:),w(:),xm(:),before(:,:)
  integer::n,p,i
  read(*,*)n,p
  allocate(x(n,p),y(n),w(n))
  do i=1,n;read(*,*)x(i,:);end do
  read(*,*)y;read(*,*)w;before=x
  call emit('y_mean',reshape([ridge_target_mean(y)],[1,1]))
  call emit('y_weighted_mean',reshape([ridge_target_mean(y,w)],[1,1]))
  xm=ridge_dense_means(x);call emit('x_mean',reshape(xm,[1,p]))
  call emit('centered',x-spread(xm,1,n))
  xm=ridge_dense_means(x,w);call emit('x_weighted_mean',reshape(xm,[1,p]))
  call emit('weighted_centered',x-spread(xm,1,n))
  call emit('mass',reshape([ridge_numpy_sum(w)],[1,1]))
  call emit('preserved',reshape([real(merge(1,0,all(x==before)),dp)],[1,1]))
contains
  subroutine emit(field,a)
    character(*),intent(in)::field
    real(dp),intent(in)::a(:,:)
    print *,field,size(a,1),size(a,2)
    write(*,'(*(ES26.17E3,1X))')reshape(a,[size(a)])
  end subroutine
end program
