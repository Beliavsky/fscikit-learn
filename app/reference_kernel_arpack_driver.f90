program reference_kernel_arpack_driver
  use sklearn_common,only:dp
  use sklearn_kernel_pca,only:kernel_pca
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  implicit none
  type(kernel_pca)::model
  real(dp),allocatable::x(:,:),q(:,:),z(:,:),t(:,:),inverse(:,:)
  character(1024)::path
  character(16),parameter::kernels(7)=[character(16)::'linear','rbf','poly','cosine','precomputed','sigmoid','callable']
  integer::n,p,m,kernel,solver,train,query,inverse_fit,remove,i,unit
  call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
  read(unit,*)n,p,m,model%n_components,kernel,solver,train,query,inverse_fit,remove, &
    model%tol,model%max_iter,model%random_state,model%gamma,model%coef0
  allocate(x(n,p),q(m,p))
  do i=1,n
    read(unit,*)x(i,:)
  end do
  do i=1,m
    read(unit,*)q(i,:)
  end do
  close(unit);model%kernel=kernels(kernel+1);model%degree=2
  if(kernel==6)model%kernel_function=>callable_rbf
  model%eigen_solver='arpack';if(solver==1)model%eigen_solver='auto'
  model%fit_inverse_transform=inverse_fit==1;model%remove_zero_eig=remove==1
  if(train==0)then
    z=model%fit_transform(x)
  else if(train==1)then
    z=model%fit_transform(csr_from_dense(x))
  else
    z=model%fit_transform(raw(x))
  end if
  if(query==0)then
    t=model%transform(q)
  else if(query==1)then
    t=model%transform(csr_from_dense(q))
  else
    t=model%transform(raw(q))
  end if
  write(*,*)size(model%eigenvalues_)
  call vector(model%eigenvalues_);call vector(reshape(model%eigenvectors_,[size(model%eigenvectors_)]))
  call vector(reshape(z,[size(z)]));call vector(reshape(t,[size(t)]))
  if(model%fit_inverse_transform)then
    inverse=model%inverse_transform(t);call vector(reshape(inverse,[size(inverse)]))
  else
    write(*,'(A)')''
  end if
contains
  function callable_rbf(a,b)result(value)
    real(dp),intent(in)::a(:),b(:)
    real(dp)::value
    value=exp(-.4_dp*sum((a-b)**2))
  end function
  function raw(a)result(matrix)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::matrix
    integer::r,j,k,ptr(size(a,1)+1),cols(3*size(a))
    real(dp)::data(3*size(a))
    k=1;ptr(1)=1
    do r=1,size(a,1)
      do j=size(a,2),1,-1
        cols(k:k+2)=j;data(k:k+2)=[.6_dp*a(r,j),.4_dp*a(r,j),0._dp];k=k+3
      end do
      ptr(r+1)=k
    end do
    matrix=csr_from_arrays(size(a,1),size(a,2),ptr,cols,data)
  end function
  subroutine vector(a)
    real(dp),intent(in)::a(:)
    write(*,'(*(es26.17e3,1x))')a
  end subroutine
end program
