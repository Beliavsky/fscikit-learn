program reference_pls_economy_driver
 use sklearn_common,only:dp
 use sklearn_cross_decomposition,only:pls_svd
 implicit none
 type(pls_svd)::model,fresh
 real(dp),allocatable::x(:,:),y(:,:),qx(:,:),qy(:,:),z(:,:)
 integer::n,p,q,m,k,scale,rank_y,ios,id
 id=0
 do
  read(*,*,iostat=ios)n,p,q,m,k,scale,rank_y
  if(ios/=0)exit
  allocate(x(n,p),y(n,q),qx(m,p),qy(m,q));read(*,*)x;read(*,*)y;read(*,*)qx;read(*,*)qy
  model=fresh;model%n_components=k;model%scale=scale/=0
  if(rank_y==1)then
   z=model%fit_transform(x,y(:,1))
  else
   z=model%fit_transform(x,y)
  end if
  id=id+1;write(*,'(a,i0)')'CASE ',id
  write(*,*)model%n_features_in_,model%n_targets_,model%training_dim_
  write(*,'(*(es25.16e3,1x))')model%x_mean_
  write(*,'(*(es25.16e3,1x))')model%y_mean_
  write(*,'(*(es25.16e3,1x))')model%x_std_
  write(*,'(*(es25.16e3,1x))')model%y_std_
  write(*,'(*(es25.16e3,1x))')model%x_weights_
  write(*,'(*(es25.16e3,1x))')model%y_weights_
  write(*,'(*(es25.16e3,1x))')z
  write(*,'(*(es25.16e3,1x))')model%transform_y(y)
  write(*,'(*(es25.16e3,1x))')model%transform(qx)
  write(*,'(*(es25.16e3,1x))')model%transform_y(qy)
  deallocate(x,y,qx,qy,z)
 end do
end program
