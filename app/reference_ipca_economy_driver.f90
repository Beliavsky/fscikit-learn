program reference_ipca_economy_driver
 use sklearn_common,only:dp
 use sklearn_incremental_pca,only:incremental_pca
 implicit none
 type(incremental_pca)::model,fresh
 real(dp),allocatable::x(:,:),q(:,:),z(:,:)
 integer,allocatable::counts(:)
 integer::n,p,m,k,b,w,mode,nb,ios,id,step,first,last
 id=0
 do
  read(*,*,iostat=ios)n,p,m,k,b,w,mode,nb
  if(ios/=0)exit
  allocate(x(n,p),q(m,p),counts(nb));if(nb>0)read(*,*)counts
  read(*,*)x;read(*,*)q
  model=fresh;model%n_components=k;model%batch_size=b;model%whiten=w/=0
  if(mode==0)then
   call model%fit(x);call emit()
  else
   first=1
   do step=1,nb
    last=first+counts(step)-1;call model%partial_fit(x(first:last,:));call emit();first=last+1
   end do
  end if
  deallocate(x,q,counts)
 end do
contains
 subroutine emit()
  id=id+1;write(*,'(a,i0)')'CASE ',id
  write(*,*)model%n_samples_seen_,model%n_features_in_,model%n_components_,model%batch_size_
  write(*,'(*(es25.16e3,1x))')model%components_
  write(*,'(*(es25.16e3,1x))')model%mean_
  write(*,'(*(es25.16e3,1x))')model%var_
  write(*,'(*(es25.16e3,1x))')model%singular_values_
  write(*,'(*(es25.16e3,1x))')model%explained_variance_
  write(*,'(*(es25.16e3,1x))')model%explained_variance_ratio_
  write(*,'(*(es25.16e3,1x))')model%noise_variance_
  write(*,'(*(es25.16e3,1x))')model%transform(x)
  z=model%transform(q);write(*,'(*(es25.16e3,1x))')z
  write(*,'(*(es25.16e3,1x))')model%inverse_transform(z)
 end subroutine
end program
