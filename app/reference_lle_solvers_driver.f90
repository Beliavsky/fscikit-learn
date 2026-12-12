program reference_lle_solvers_driver
 use sklearn_common,only:dp
 use sklearn_locally_linear,only:locally_linear_embedding
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(locally_linear_embedding)::model
 type(legacy_random_state)::stream
 real(dp),allocatable::x(:,:),q(:,:),z(:,:),projection(:,:)
 real(dp)::tail(8)
 integer::n,p,m,k,d,seed,borrowed,max_iter,i,unit
 character(512)::path
 character(8)::method,solver
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)n,p,m,k,d,max_iter,seed,borrowed
 read(unit,*)method,solver
 read(unit,*)model%reg,model%hessian_tol,model%modified_tol,model%tol
 allocate(x(n,p),q(m,p))
 do i=1,n
  read(unit,*)x(i,:)
 end do
 do i=1,m
  read(unit,*)q(i,:)
 end do
 close(unit)
 model%n_neighbors=k;model%n_components=d;model%max_iter=max_iter;model%random_state=seed
 model%method=method;model%eigen_solver=solver;call stream%seed(max(seed,0))
 if(borrowed==1)then
  z=model%fit_transform(x,stream)
 else
  z=model%fit_transform(x)
 end if
 projection=model%transform(q)
 do i=1,8
  tail(i)=stream%uniform()
 end do
 write(*,'(i0)')merge(1,0,model%eigen_solver_used_=='arpack')
 write(*,'(*(es25.16e3,1x))')z
 write(*,'(*(es25.16e3,1x))')projection
 write(*,'(*(es25.16e3,1x))')model%reconstruction_error_,tail
end program
