program reference_ica_economy_driver
 use sklearn_common,only:dp
 use sklearn_fast_ica,only:fast_ica
 implicit none
 type(fast_ica)::model,fresh
 integer::n,p,k,m,seed,limit,solver,algorithm,whiten,fun,ios,id
 real(dp)::tol
 real(dp),allocatable::x(:,:),q(:,:),z(:,:)
 id=0
 do
  read(*,*,iostat=ios)n,p,k,m,seed,limit,solver,algorithm,whiten,fun,tol
  if(ios/=0)exit
  allocate(x(n,p),q(m,p));read(*,*)x;read(*,*)q
  model=fresh;model%n_components=k;model%random_state=seed;model%max_iter=limit;model%tol=tol
  if(solver==1)model%whiten_solver='eigh'
  if(algorithm==1)model%algorithm='deflation'
  if(whiten==1)model%whiten='arbitrary-variance'
  if(whiten==2)model%whiten='none'
  if(fun==1)model%fun='cube'
  z=model%fit_transform(x);id=id+1;write(*,'(a,i0)')'CASE ',id
  write(*,*)model%n_iter_,size(model%components_,1),merge(1,0,allocated(model%whitening_))
  write(*,'(*(es25.16e3,1x))')model%components_
  write(*,'(*(es25.16e3,1x))')model%mixing_
  if(allocated(model%whitening_))then
   write(*,'(*(es25.16e3,1x))')model%whitening_
  else
   write(*,*)
  end if
  write(*,'(*(es25.16e3,1x))')model%unmixing_
  write(*,'(*(es25.16e3,1x))')model%mean_
  write(*,'(*(es25.16e3,1x))')z
  write(*,'(*(es25.16e3,1x))')model%transform(x)
  write(*,'(*(es25.16e3,1x))')model%transform(q)
  write(*,'(*(es25.16e3,1x))')model%inverse_transform(model%transform(q))
  deallocate(x,q,z)
 end do
end program
