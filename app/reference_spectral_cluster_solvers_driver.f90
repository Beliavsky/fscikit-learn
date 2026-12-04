program reference_spectral_cluster_solvers_driver
  use iso_fortran_env,only:int64
  use sklearn_common,only:dp,require
  use sklearn_cluster,only:spectral_clustering
  use sklearn_spectral,only:spectral_vectors_from_affinity
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(spectral_clustering)::model
  type(legacy_random_state)::state
  real(dp),allocatable::x(:,:),diagnostic(:,:)
  integer,allocatable::labels(:)
  integer::n,p,solver,assignment,storage,mode,i,unit,components,connected
  real(dp)::probe_normal,probe_uniform
  integer(int64)::probe_raw
  logical::source_sparse
  character(1024)::path
  character(32)::affinity
  character(20),parameter::assignments(3)=[character(20)::'kmeans','discretize','cluster_qr']
  call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
  read(unit,*)n,p,model%n_clusters,model%n_components,solver,assignment,model%random_state,model%n_init, &
    model%eigen_tol,storage,mode,model%gamma,model%n_neighbors
  read(unit,*)affinity
  allocate(x(n,p))
  do i=1,n
    read(unit,*)x(i,:)
  end do
  close(unit);model%eigen_solver='arpack';if(solver==1)model%eigen_solver='lobpcg'
  if(solver<0)model%eigen_solver='bad'
  model%assign_labels='bad';if(assignment>=0)model%assign_labels=assignments(assignment+1)
  model%affinity=affinity
  if(mode==1)then
    if(storage==1)then
      labels=spectral_clustering(csr_from_dense(x),model%n_clusters,model%n_components,model%eigen_solver, &
        model%random_state,model%n_init,model%eigen_tol,model%assign_labels)
    else
      labels=spectral_clustering(x,model%n_clusters,model%n_components,model%eigen_solver, &
        model%random_state,model%n_init,model%eigen_tol,model%assign_labels)
    end if
    model%affinity='precomputed'
  end if
  if(storage==1)then
    call model%fit(csr_from_dense(x))
  else
    call model%fit(x)
  end if
  if(mode==1)call require(all(labels==model%labels_),'functional/model spectral clustering agreement')
  components=model%n_components;if(components==0)components=model%n_clusters
  source_sparse=any(model%affinity==[character(32)::'nearest_neighbors','precomputed_nearest_neighbors'])
  if(storage==1.and.model%affinity=='precomputed')source_sparse=.true.
  call state%seed(model%random_state)
  diagnostic=spectral_vectors_from_affinity(model%affinity_matrix_,components,.false.,connected,source_sparse, &
    eigen_solver=model%eigen_solver,eigen_tol=model%eigen_tol,rng=state)
  call require(all(diagnostic==model%embedding_),'captured embedding state matches the fitted model')
  probe_normal=state%normal();probe_raw=state%raw_uint32();probe_uniform=state%uniform()
  write(*,*)trim(model%eigen_solver_used_),model%eigen_info_,model%n_connected_components_,size(model%embedding_,2)
  write(*,*)model%labels_
  write(*,'(*(es26.17e3,1x))')model%embedding_
  write(*,'(*(es26.17e3,1x))')model%affinity_matrix_
  write(*,*)probe_normal,probe_raw,probe_uniform
end program
