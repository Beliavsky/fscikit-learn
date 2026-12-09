program reference_kmeans_state_driver
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use sklearn_cluster,only:kmeans,bisecting_kmeans,k_means,kmeans_result
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 implicit none
 type(kmeans)::model
 type(bisecting_kmeans)::tree
 type(kmeans_result)::result
 type(legacy_random_state)::rng,probe
 type(csr_matrix)::sx,sq
 real(dp),allocatable::x(:,:),base(:,:),q(:,:),w(:),qw(:),initial(:,:),distance(:,:),extra(:,:),centers(:,:)
 integer,allocatable::labels(:),prediction(:)
 real(dp)::inertia,scores(2),discard,normals(5)
 integer(int64)::seed,raw(630)
 integer::kind,algorithm,method,strategy,layout,runs,limit,prime,n,p,k,ios,stage,i,storage,query_storage
 character(16)::algo,init
 real(dp),parameter::scales(4)=[1._dp,1.25_dp,.8_dp,1.1_dp]
 do
  read(*,*,iostat=ios)kind,algorithm,method,strategy,layout,runs,limit,prime,seed,n,p,k
  if(ios<0)exit
  call require(ios==0,'invalid KMeans shared-state request')
  allocate(base(n,p),x(n,p),q(5,p),w(n),qw(5),initial(k,p))
  read(*,*)base;read(*,*)q;read(*,*)w;read(*,*)qw
  initial=base(:k,:);algo='lloyd';if(algorithm==1)algo='elkan'
  init='k-means++';if(method==1)init='random'
  model=kmeans(n_clusters=k,n_init=runs,max_iter=limit,algorithm=algo,init=init)
  if(method==2)model%initial_centers=initial
  tree=bisecting_kmeans(n_clusters=k,n_init=runs,max_iter=limit,algorithm=algo,init=init)
  if(strategy==1)tree%bisecting_strategy='largest_cluster'
  call seed_legacy_uint32(rng,seed)
  if(prime==1)discard=rng%normal()
  do stage=1,4
   x=base*scales(stage);storage=0
   select case(layout)
   case(1);storage=1
   case(2);storage=mod(stage+1,2)
   case(3);storage=mod(stage,2)
   end select
   query_storage=mod(stage+layout,2);sx=csr_from_dense(x);sq=csr_from_dense(q)
   if(kind==0)then
    if(stage==4)then
     if(storage==0)then
      result=k_means(x,k,sample_weight=w,init=init,n_init=runs,max_iter=limit,init_centers=model%initial_centers,algorithm=algo,random_state_stream=rng)
     else
      result=k_means(sx,k,sample_weight=w,init=init,n_init=runs,max_iter=limit,init_centers=model%initial_centers,algorithm=algo,random_state_stream=rng)
     end if
     model%cluster_centers_=result%centers;model%labels_=result%labels;model%inertia_=result%inertia
     model%n_features_in_=p;model%n_iter_=result%n_iter;model%n_init_effective_=result%n_init
    else if(storage==0)then
     select case(stage)
     case(1);call model%fit(x,sample_weight=w,random_state_stream=rng)
     case(2);labels=model%fit_predict(x,w,rng)
     case(3);extra=model%fit_transform(x,w,rng)
     end select
    else
     select case(stage)
     case(1);call model%fit(sx,sample_weight=w,random_state_stream=rng)
     case(2);labels=model%fit_predict(sx,w,rng)
     case(3);extra=model%fit_transform(sx,w,rng)
     end select
    end if
    print *,model%n_features_in_,model%n_iter_,model%n_init_effective_
    centers=model%cluster_centers_;inertia=model%inertia_
    print *,model%labels_
    if(query_storage==0)then
     prediction=model%predict(q);distance=model%transform(q);scores(1)=model%score(q,qw)
    else
     prediction=model%predict(sq);distance=model%transform(sq);scores(1)=model%score(sq,qw)
    end if
    if(storage==0)then
     scores(2)=model%score(x,w)
    else
     scores(2)=model%score(sx,w)
    end if
   else
    if(storage==0)then
     select case(stage)
     case(1,4);call tree%fit(x,w,rng)
     case(2);labels=tree%fit_predict(x,w,rng)
     case(3);extra=tree%fit_transform(x,w,rng)
     end select
    else
     select case(stage)
     case(1,4);call tree%fit(sx,w,rng)
     case(2);labels=tree%fit_predict(sx,w,rng)
     case(3);extra=tree%fit_transform(sx,w,rng)
     end select
    end if
    print *,tree%n_features_in_,tree%node_count_
    centers=tree%cluster_centers_;inertia=tree%inertia_;print *,tree%labels_
    if(query_storage==0)then
     prediction=tree%predict(q);distance=tree%transform(q);scores(1)=tree%score(q,qw)
    else
     prediction=tree%predict(sq);distance=tree%transform(sq);scores(1)=tree%score(sq,qw)
    end if
    if(storage==0)then
     scores(2)=tree%score(x,w)
    else
     scores(2)=tree%score(sx,w)
    end if
   end if
   print *,centers;print *,inertia;print *,prediction;print *,distance;print *,scores
   if(stage==2)then
    print *,labels;deallocate(labels)
   else
    print *
   end if
   if(stage==3)then
    print *,extra;deallocate(extra)
   else
    print *
   end if
   if(kind==1)then
    print *,tree%tree_centers_;print *,tree%children_;print *,tree%tree_leaf_labels_;print *,tree%tree_sample_counts_;print *,tree%tree_scores_
   else
    print *;print *;print *;print *;print *
   end if
   probe=rng
   do i=1,5
    normals(i)=probe%normal()
   end do
   do i=1,630
    raw(i)=probe%raw_uint32()
   end do
   print *,normals;print *,raw
  end do
  deallocate(base,x,q,w,qw,initial)
 end do
end program
