program reference_mds_random_state
 use sklearn_common,only:dp
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_smacof,only:smacof,smacof_result
 use sklearn_mds,only:mds
 implicit none
 type(legacy_random_state)::rng
 type(smacof_result)::fit
 type(mds)::model
 real(dp),allocatable::x(:,:),init(:,:),z(:,:)
 real(dp)::eps,v,stress,tail(8)
 integer::n,p,k,initial,seed,predraw,runs,limit,metric,norm,api,repeats,i,j,t,ios,iterations
 character(5)::normalized
 do
  read(*,*,iostat=ios)n,p,k,initial,seed,predraw,runs,limit,metric,norm,api,repeats,eps
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  if(initial>0)then
   allocate(init(n,initial));do i=1,n;read(*,*)init(i,:);end do
  end if
  normalized='auto';if(norm==1)normalized='false';if(norm==2)normalized='true'
  call rng%seed(seed)
  do i=1,predraw;v=rng%normal();end do
  model%n_components=k;model%n_init=runs;model%max_iter=limit;model%metric=metric==1
  model%normalized_stress=normalized;model%eps=eps;model%random_state=-99
  model%dissimilarity='precomputed';if(api==3)model%dissimilarity='euclidean'
  do t=1,repeats
   if(api<2)then
    if(api==0)then
     fit=smacof(x,random_state=rng,n_components=k,init=init,n_init=runs,max_iter=limit,eps=eps,metric=metric==1,normalized_stress=trim(normalized))
    else
     fit=smacof(x,random_state=rng,n_components=k,init=init,n_init=runs,max_iter=limit,eps=eps,metric=metric==1,normalized_stress=norm==2)
    end if
    z=fit%embedding;stress=fit%stress;iterations=fit%n_iter
   else
    if(mod(t,2)==1)then
     z=model%fit_transform(x,init=init,random_state=rng)
    else
     call model%fit(x,init=init,random_state=rng);z=model%embedding_
    end if
    stress=model%stress_;iterations=model%n_iter_
   end if
   write(*,'(*(i0,1x))')size(z,1),size(z,2),iterations
   write(*,'(*(es26.17e3,1x))')z
   write(*,'(es26.17e3)')stress
   do j=1,8;tail(j)=rng%normal();end do
   write(*,'(*(es26.17e3,1x))')tail
   do j=1,8;tail(j)=rng%uniform();end do
   write(*,'(*(es26.17e3,1x))')tail
   write(*,'(*(i0,1x))')(rng%raw_uint32(),j=1,8)
  end do
  deallocate(x);if(allocated(init))deallocate(init)
 end do
end program
