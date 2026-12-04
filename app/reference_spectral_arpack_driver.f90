program reference_spectral_arpack_driver
  use sklearn_common,only:dp
  use sklearn_spectral,only:spectral_embedding,spectral_vectors_from_affinity
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(spectral_embedding)::model
  real(dp),allocatable::x(:,:),z(:,:),affinity(:,:),diagnostic(:,:)
  integer::n,p,components,solver,seed,normalized,drop,sparse_input,mode,i,unit,connected,info,neighbors
  real(dp)::tol,gamma
  character(1024)::path
  character(32)::affinity_name
  character(16)::used,solver_name
  call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
  read(unit,*)n,p,components,solver,seed,tol,normalized,drop,sparse_input,mode,gamma,neighbors
  read(unit,*)affinity_name
  allocate(x(n,p))
  do i=1,n
    read(unit,*)x(i,:)
  end do
  close(unit);solver_name='arpack';if(solver==1)solver_name='lobpcg'
  if(solver<0)solver_name='bad'
  if(mode==0)then
    if(sparse_input==1)then
      z=spectral_embedding(csr_from_dense(x),n_components=components,norm_laplacian=normalized==1, &
        drop_first=drop==1,eigen_solver=solver_name,random_state=seed,eigen_tol=tol)
    else
      z=spectral_embedding(x,n_components=components,norm_laplacian=normalized==1, &
        drop_first=drop==1,eigen_solver=solver_name,random_state=seed,eigen_tol=tol)
    end if
    ! Repeat internal route only for typed diagnostics; functional coordinates
    ! above are independently returned through the public function.
    affinity=x
    diagnostic=spectral_vectors_from_affinity(affinity,components,drop==1,connected,sparse_input==1,normalized==1, &
      solver_name,seed,tol,used,info)
  else
    model%n_components=components;model%eigen_solver=solver_name;model%random_state=seed;model%eigen_tol=tol
    model%affinity=affinity_name;model%gamma=gamma;model%n_neighbors=neighbors
    if(sparse_input==1)then
      z=model%fit_transform(csr_from_dense(x))
    else
      z=model%fit_transform(x)
    end if
    affinity=model%affinity_matrix_;used=model%eigen_solver_used_;info=model%eigen_info_
    connected=model%n_connected_components_
  end if
  write(*,*)size(z,1),size(z,2),connected,info,trim(used)
  write(*,'(*(es26.17e3,1x))')z
  write(*,'(*(es26.17e3,1x))')affinity
end program
