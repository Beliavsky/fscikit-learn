program reference_dictionary_economy_driver
 use sklearn_common,only:dp
 use sklearn_dictionary,only:dict_learning,dictionary_learning_result,sparse_pca
 implicit none
 type(dictionary_learning_result)::fit
 type(sparse_pca)::model,fresh
 real(dp),allocatable::x(:,:),q(:,:),z(:,:)
 real(dp)::alpha,ridge
 integer::mode,n,p,k,m,limit,method,seed,ios,id
 id=0
 do
  read(*,*,iostat=ios)mode,n,p,k,m,limit,method,seed,alpha,ridge
  if(ios/=0)exit
  allocate(x(n,p));read(*,*)x;model=fresh
  if(mode==0)then
   if(method==0)then
    fit=dict_learning(x,k,alpha,max_iter=limit,method='cd',random_state=seed)
   else
    fit=dict_learning(x,k,alpha,max_iter=limit,method='lars',random_state=seed)
   end if
   id=id+1;write(*,'(a,i0)')'CASE ',id
   write(*,*)n,p,k,fit%n_iter
   write(*,'(*(es25.16e3,1x))')fit%code
   write(*,'(*(es25.16e3,1x))')fit%dictionary
   write(*,'(*(es25.16e3,1x))')fit%errors
  else if(mode==1)then
   allocate(q(m,p));read(*,*)q
   model%n_components=k;model%max_iter=limit;model%random_state=seed
   model%alpha=alpha;model%ridge_alpha=ridge;if(method==1)model%method='lars'
   if(method==0)model%method='cd'
   z=model%fit_transform(x)
   id=id+1;write(*,'(a,i0)')'CASE ',id
   write(*,*)p,model%n_components_,model%n_iter_
   write(*,'(*(es25.16e3,1x))')model%mean_
   write(*,'(*(es25.16e3,1x))')model%components_
   write(*,'(*(es25.16e3,1x))')model%error_
   write(*,'(*(es25.16e3,1x))')z
   z=model%transform(q);write(*,'(*(es25.16e3,1x))')z
   write(*,'(*(es25.16e3,1x))')model%inverse_transform(z)
   deallocate(q)
  else
   allocate(model%components_(k,p),model%mean_(p));read(*,*)model%components_;read(*,*)model%mean_
   model%ridge_alpha=ridge;z=model%transform(x)
   id=id+1;write(*,'(a,i0)')'CASE ',id
   write(*,*)n,p,k
   write(*,'(*(es25.16e3,1x))')z
   write(*,'(*(es25.16e3,1x))')model%inverse_transform(z)
  end if
  deallocate(x)
 end do
end program
