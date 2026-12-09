program reference_affinity_state_driver
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use sklearn_cluster,only:affinity_propagation,affinity_propagation_result
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 implicit none
 type(affinity_propagation)::model
 type(affinity_propagation_result)::result
 type(csr_matrix)::sx,sq
 type(legacy_random_state)::rng,probe
 real(dp),allocatable::base(:,:),q(:,:),x(:,:),s(:,:),prefs(:),centers(:,:)
 integer,allocatable::labels(:),pred(:),indices(:)
 integer(int64)::seed,raw(630)
 real(dp)::discard,normals(5),damping
 integer::mode,n,p,pref,control,prime,ios,i,j,stage,limit,window,storage,operation
 do
  read(*,*,iostat=ios)mode,n,p,pref,control,seed,prime
  if(ios<0)exit
  call require(ios==0,'invalid affinity state request')
  if(allocated(base))deallocate(base,q,s,prefs)
  allocate(base(n,p),q(3,p),s(n,n),prefs(n))
  read(*,*)base;read(*,*)q;read(*,*)s;read(*,*)prefs
  limit=80;window=5;damping=.5_dp
  if(control==1)then
   limit=1;window=15;damping=.8_dp
  end if
  model=affinity_propagation(max_iter=limit,convergence_iter=window,damping=damping)
  if(mode>=3)model%affinity='precomputed'
  if(pref==1)model%preference_values=[-5._dp]
  if(pref==2)model%preference_values=[1._dp]
  if(pref==3)model%preference_values=prefs
  call seed_legacy_uint32(rng,seed);if(prime==1)discard=rng%normal()
  do stage=1,4
   operation=0;if(mode==4.or.(mode==5.and.mod(stage,2)==0))operation=1
   if(operation==1)then
    select case(pref)
    case(0);result=affinity_propagation(s,damping=damping,max_iter=limit,convergence_iter=window,random_state_stream=rng)
    case(1);result=affinity_propagation(s,-5._dp,damping,limit,window,random_state_stream=rng)
    case(2);result=affinity_propagation(s,1._dp,damping,limit,window,random_state_stream=rng)
    case(3);result=affinity_propagation(s,prefs,damping,limit,window,random_state_stream=rng)
    end select
    print *,result%n_iter,size(result%cluster_centers_indices)
    print *,result%cluster_centers_indices;print *,result%labels
    print *;print *;print *
   else
    storage=0;if(mode==1.or.(mode==2.and.mod(stage,2)==0))storage=1
    x=base
    if(mode>=3)x=s
    if(storage==1)then
     sx=csr_from_dense(x)
     if(mod(stage,2)==0)then
      labels=model%fit_predict(sx,rng)
     else
      call model%fit(sx,rng)
     end if
    else
     if(mod(stage,2)==0)then
      labels=model%fit_predict(x,rng)
     else
      call model%fit(x,rng)
     end if
    end if
    print *,model%n_iter_,size(model%cluster_centers_indices_)
    print *,model%cluster_centers_indices_;print *,model%labels_
    print *,model%affinity_matrix_
    if(mode<3)then
     if(mod(stage,2)==0)then
      sq=csr_from_dense(q);pred=model%predict(sq)
     else
      pred=model%predict(q)
     end if
     if(allocated(model%cluster_centers_csr_))then
      centers=model%cluster_centers_csr_%to_dense()
     else
      centers=model%cluster_centers_
     end if
     print *,pred;print *,centers
    else
     print *;print *
    end if
   end if
   probe=rng
   do i=1,5;normals(i)=probe%normal();end do
   do i=1,630;raw(i)=probe%raw_uint32();end do
   print *,normals;print *,raw
  end do
 end do
end program
