program reference_affinity_propagation_driver
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:affinity_propagation,affinity_propagation_result
 implicit none
 type(affinity_propagation)::model,fresh
 type(affinity_propagation_result)::value
 real(dp),allocatable::x(:,:),query(:,:),preferences(:),original(:,:)
 real(dp)::damping
 integer,allocatable::prediction(:)
 integer::mode,n,p,nq,kind,npref,limit,window,seed,ios,i
 do
  read(*,*,iostat=ios)mode,n,p,nq,kind,npref,damping,limit,window,seed
  if(ios/=0)exit
  allocate(x(n,p),query(nq,p),preferences(npref))
  do i=1,n
   read(*,*)x(i,:)
  end do
  do i=1,nq
   read(*,*)query(i,:)
  end do
  if(npref>0)read(*,*)preferences
  original=x;model=fresh;model%damping=damping;model%max_iter=limit
  model%convergence_iter=window;model%random_state=seed
  if(kind==1)model%preference=preferences(1)
  if(kind==2)model%preference_values=preferences
  if(mode>0)model%affinity='precomputed'
  if(mode<2)then
   call model%fit(x)
   print *,model%n_features_in_,model%n_iter_,merge(1,0,model%converged_),size(model%cluster_centers_indices_)
   print *,model%cluster_centers_indices_
   print *,model%labels_
   do i=1,n
    print '(*(es26.17e3,1x))',model%affinity_matrix_(i,:)
   end do
   if(mode==0)then
    prediction=model%predict(query);print *,prediction
    do i=1,size(model%cluster_centers_indices_)
     print '(*(es26.17e3,1x))',model%cluster_centers_(i,:)
    end do
   end if
  else
   select case(kind)
   case(0);value=affinity_propagation(x,damping=damping,max_iter=limit,convergence_iter=window,random_state=seed)
   case(1);value=affinity_propagation(x,preferences(1),damping,limit,window,seed)
   case(2);value=affinity_propagation(x,preferences,damping,limit,window,seed)
   end select
   print *,value%n_iter,size(value%cluster_centers_indices)
   print *,value%cluster_centers_indices
   print *,value%labels
  end if
  call require(all(x==original),'affinity fit/function mutated owned input')
  deallocate(x,query,preferences,original)
 end do
end program
