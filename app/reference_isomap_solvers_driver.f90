program reference_isomap_solvers_driver
  use sklearn_common,only:dp
  use sklearn_manifold,only:isomap
  use sklearn_kernel_pca,only:kernel_pca
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(isomap)::model
  type(kernel_pca)::kernel
  type(legacy_random_state)::rng
  real(dp),allocatable::x(:,:),q(:,:),embedding(:,:),projected(:,:),values(:),vectors(:,:),distances(:,:)
  real(dp),allocatable::g(:,:),means(:)
  real(dp)::tol,radius,error,next(3),energies(2)
  integer::input,output,n,p,m,qp,family,storage,qstorage,components,neighbors,solver,iterations,seed,path,callmode,i,configured
  character(1024)::filename
  character(8),parameter::paths(*)=[character(8)::'auto','FW','D']
  character(16),parameter::solvers(*)=[character(16)::'auto','dense','arpack']
  call get_command_argument(1,filename);open(newunit=input,file=trim(filename),status='old')
  call get_command_argument(2,filename);open(newunit=output,file=trim(filename),status='replace')
  read(input,*)n,p,m,qp,family,storage,qstorage,components,neighbors,solver,iterations,seed,path,callmode,tol,radius
  allocate(x(n,p),q(m,qp));read(input,*)x;read(input,*)q;call rng%seed(seed)
  if(family==0)then
    model%n_components=components;model%n_neighbors=neighbors;model%radius=radius;model%path_method=paths(path+1)
    model%tol=tol;model%max_iter=iterations
    if(solver>=0.and.solver<3)model%eigen_solver=solvers(solver+1)
    if(solver==3)model%eigen_solver='randomized'
    if(storage>0)model%metric='precomputed'
    if(storage==2)then
      if(callmode==0)then
        embedding=model%fit_transform(csr_from_dense(x,.true.),rng)
      else
        call model%fit(csr_from_dense(x,.true.),rng);embedding=model%embedding_
      endif
    else
      if(callmode==0)then
        embedding=model%fit_transform(x,rng)
      else
        call model%fit(x,rng);embedding=model%embedding_
      endif
    endif
    if(qstorage==1)then
      projected=model%transform(csr_from_dense(q,.true.))
    else
      projected=model%transform(q)
    endif
    values=model%kernel_pca_%eigenvalues_;vectors=model%kernel_pca_%eigenvectors_;distances=model%dist_matrix_
    error=model%reconstruction_error();configured=0
    g=-.5_dp*distances**2;means=sum(g,dim=1)/n
    g=g-spread(means,1,n)-spread(means,2,n)+sum(means)/n
    energies=[sum(g*g),sum(values**2)]
    do i=1,3
      if(model%kernel_pca_%eigen_solver==solvers(i))configured=i-1
    enddo
  else
    kernel%n_components=components;kernel%tol=tol;kernel%max_iter=iterations
    if(solver>=0)kernel%eigen_solver=solvers(solver+1)
    kernel%kernel='linear'
    if(storage>0)kernel%kernel='precomputed'
    embedding=kernel%fit_transform(x,rng);projected=kernel%transform(q)
    values=kernel%eigenvalues_;vectors=kernel%eigenvectors_;allocate(distances(0,0));error=0;configured=0;energies=0
    do i=1,3
      if(kernel%eigen_solver==solvers(i))configured=i-1
    enddo
  endif
  do i=1,3
    next(i)=rng%uniform()
  enddo
  write(output,*)n,m,size(values),configured
  write(output,'(*(es25.16e3,1x))')embedding
  write(output,'(*(es25.16e3,1x))')projected
  write(output,'(*(es25.16e3,1x))')values
  write(output,'(*(es25.16e3,1x))')vectors
  write(output,'(*(es25.16e3,1x))')distances
  write(output,'(es25.16e3)')error
  write(output,'(*(es25.16e3,1x))')next
  write(output,'(*(es25.16e3,1x))')energies
  close(input);close(output)
end program
