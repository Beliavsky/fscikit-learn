program reference_pca_economy_driver
 use sklearn_common,only:dp
 use sklearn_decomposition,only:pca
 implicit none
 type(pca)::model,fresh
 integer::n,p,m,k,white,mode,solver,i,ios,id
 real(dp)::fraction
 real(dp),allocatable::x(:,:),q(:,:),z(:,:)
 id=0
 do
  read(*,*,iostat=ios)n,p,m,k,white,mode,solver,fraction
  if(ios/=0)exit
  model=fresh;model%n_components=k;model%whiten=white/=0;model%variance_fraction=fraction
  if(solver==1)model%svd_solver='auto'
  if(solver==2)model%svd_solver='randomized'
  select case(mode)
  case(1);model%dimension_mode='variance'
  case(2);model%dimension_mode='mle'
  case(3);model%dimension_mode='zero'
  end select
  allocate(x(n,p),q(m,p));read(*,*)x;read(*,*)q
  z=model%fit_transform(x);id=id+1;write(*,'(a,i0)')'CASE ',id
  write(*,*)model%n_samples_,model%n_features_in_,model%n_components_
  write(*,'(a)')trim(model%fit_svd_solver_)
  write(*,'(*(es25.16e3,1x))')model%mean_
  write(*,'(*(es25.16e3,1x))')model%components_
  write(*,'(*(es25.16e3,1x))')model%singular_values_
  write(*,'(*(es25.16e3,1x))')model%explained_variance_
  write(*,'(*(es25.16e3,1x))')model%explained_variance_ratio_
  write(*,'(*(es25.16e3,1x))')model%noise_variance_
  write(*,'(*(es25.16e3,1x))')z
  write(*,'(*(es25.16e3,1x))')model%transform(x)
  write(*,'(*(es25.16e3,1x))')model%transform(q)
  write(*,'(*(es25.16e3,1x))')model%inverse_transform(model%transform(q))
  deallocate(x,q,z)
 end do
end program
