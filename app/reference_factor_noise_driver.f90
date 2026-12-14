program reference_factor_noise_driver
 use sklearn_common,only:dp
 use sklearn_factor_analysis,only:factor_analysis
 implicit none
 type(factor_analysis)::model,fresh
 real(dp),allocatable::x(:,:),q(:,:),z(:,:)
 integer::n,p,k,solver,rotation,limit,power,seed,ios,id
 id=0
 do
  read(*,*,iostat=ios)n,p,k,solver,rotation,limit,power,seed
  if(ios/=0)exit
  model=fresh;allocate(x(n,p),q(3,p),model%noise_variance_init(p))
  read(*,*)x;read(*,*)q;read(*,*)model%noise_variance_init
  model%n_components=k;model%max_iter=limit;model%iterated_power=power;model%random_state=seed
  if(solver==1)model%svd_method='randomized'
  if(rotation==1)model%rotation='varimax'
  if(rotation==2)model%rotation='quartimax'
  z=model%fit_transform(x);id=id+1;write(*,'(a,i0)')'CASE ',id
  write(*,*)model%n_iter_,size(model%components_,1),merge(1,0,model%converged_)
  write(*,'(*(es25.16e3,1x))')model%mean_
  write(*,'(*(es25.16e3,1x))')model%noise_variance_
  write(*,'(*(es25.16e3,1x))')model%loglike_
  write(*,'(*(es25.16e3,1x))')model%components_
  write(*,'(*(es25.16e3,1x))')z
  z=model%transform(q);write(*,'(*(es25.16e3,1x))')z
  write(*,'(*(es25.16e3,1x))')model%get_covariance()
  deallocate(x,q)
 end do
end program
