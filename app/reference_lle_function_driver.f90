program reference_lle_function_driver
 use sklearn,only:dp,locally_linear_embedding,lle_result,nearest_neighbors,csr_matrix,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(lle_result)::answer
 type(nearest_neighbors)::search
 type(legacy_random_state)::rng
 type(csr_matrix)::sparse
 real(dp),allocatable::x(:,:)
 real(dp)::tail(8),reg,tol,hessian_tol,modified_tol,power
 integer::n,p,k,d,max_iter,seed,borrowed,mode,unit,i
 character(512)::path
 character(16)::method,solver,algorithm,metric
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)n,p,k,d,max_iter,seed,borrowed,mode
 read(unit,*)method,solver,algorithm,metric
 read(unit,*)reg,tol,hessian_tol,modified_tol,power
 allocate(x(n,p))
 do i=1,n
  read(unit,*)x(i,:)
 end do
 close(unit);call rng%seed(max(seed,0))
 if(mode/=0)then
  search%algorithm=algorithm;search%metric=metric;search%p=power;search%n_neighbors=3
  if(mode==2)then
   sparse=csr_from_dense(x);call search%fit(sparse)
  else if(mode/=3)then
   call search%fit(x)
  end if
 end if
 if(mode==0)then
  if(borrowed==1)then
   answer=locally_linear_embedding(x,k,d,random_state=rng,reg=reg,eigen_solver=solver,tol=tol,max_iter=max_iter,method=method,hessian_tol=hessian_tol,modified_tol=modified_tol)
  else
   answer=locally_linear_embedding(x,k,d,random_state=seed,reg=reg,eigen_solver=solver,tol=tol,max_iter=max_iter,method=method,hessian_tol=hessian_tol,modified_tol=modified_tol)
  end if
 else
  if(borrowed==1)then
   answer=locally_linear_embedding(search,k,d,random_state=rng,reg=reg,eigen_solver=solver,tol=tol,max_iter=max_iter,method=method,hessian_tol=hessian_tol,modified_tol=modified_tol)
  else
   answer=locally_linear_embedding(search,k,d,random_state=seed,reg=reg,eigen_solver=solver,tol=tol,max_iter=max_iter,method=method,hessian_tol=hessian_tol,modified_tol=modified_tol)
  end if
 end if
 do i=1,8
  tail(i)=rng%uniform()
 end do
 write(*,'(*(es25.16e3,1x))')answer%embedding
 write(*,'(*(es25.16e3,1x))')answer%reconstruction_error,tail
end program
