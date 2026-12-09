program reference_bisecting_callback_driver
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use sklearn_cluster,only:bisecting_kmeans
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 implicit none
 type(bisecting_kmeans)::model
 type(csr_matrix)::sx,sq
 type(legacy_random_state)::rng,probe
 real(dp)::base(31,3),q(5,3),w(31),qw(5),x(31,3),trace(12,13),discard,normals(5),score
 real(dp),allocatable::dist(:,:),extra(:,:)
 integer,allocatable::pred(:),ep(:)
 integer(int64)::seed,raw(630)
 integer::kind,layout,strategy,algorithm,runs,prime,limit,k,ios,stage,storage,i,j,calls
 do
  read(*,*,iostat=ios)kind,layout,algorithm,strategy,runs,limit,k,seed,prime
  if(ios<0)exit
  call require(ios==0,'invalid callable KMeans request')
  read(*,*)base;read(*,*)q;read(*,*)w;read(*,*)qw
  model=bisecting_kmeans(n_clusters=k,n_init=runs,max_iter=limit,init='callable')
  if(algorithm==1)model%algorithm='elkan'
  if(strategy==1)model%bisecting_strategy='largest_cluster'
  model%init_callback=>initialize;model%init_csr_callback=>initialize_csr
  call seed_legacy_uint32(rng,seed);if(prime==1)discard=rng%normal()
  do stage=1,4
   calls=0;trace=0;x=base*(1+.1_dp*real(stage-1,dp))
   storage=0;if(layout==1.or.(layout==2.and.mod(stage,2)==0).or.(layout==3.and.mod(stage,2)==1))storage=1
   sx=csr_from_dense(x)
   if(storage==0)then
    select case(stage)
    case(2);ep=model%fit_predict(x,w,rng)
    case(3);extra=model%fit_transform(x,w,rng)
    case default;call model%fit(x,sample_weight=w,random_state_stream=rng)
    end select
   else
    select case(stage)
    case(2);ep=model%fit_predict(sx,w,rng)
    case(3);extra=model%fit_transform(sx,w,rng)
    case default;call model%fit(sx,sample_weight=w,random_state_stream=rng)
    end select
   end if
   print *,model%n_features_in_,model%node_count_,calls
   print *,model%cluster_centers_;print *,model%labels_;print *,model%inertia_;print *,trace(:calls,:)
   if(mod(stage,2)==0)then
    sq=csr_from_dense(q);pred=model%predict(sq);dist=model%transform(sq);score=model%score(sq,qw)
   else
    pred=model%predict(q);dist=model%transform(q);score=model%score(q,qw)
   end if
   print *,pred;print *,dist;print *,score
   if(allocated(ep))then
    print *,ep;deallocate(ep)
   else
    print *
   end if
   if(allocated(extra))then
    print *,extra;deallocate(extra)
   else
    print *
   end if
   print *,model%tree_centers_;print *,model%children_;print *,model%tree_leaf_labels_
   print *,model%tree_sample_counts_;print *,model%tree_scores_
   probe=rng
   do i=1,5;normals(i)=probe%normal();end do
   do i=1,630;raw(i)=probe%raw_uint32();end do
   print *,normals;print *,raw
  end do
 end do
contains
 function initialize(x,n_clusters,random_state)result(centers)
  real(dp),intent(in)::x(:,:)
  integer,intent(in)::n_clusters
  type(legacy_random_state),intent(inout)::random_state
  real(dp),allocatable::centers(:,:)
  integer::ids(n_clusters),r,c
  do r=1,n_clusters
   ids(r)=1+mod((r-1)*7,size(x,1))
   if(kind==1)ids(r)=random_state%integer_index(size(x,1))
   if(kind==2)ids(r)=1+int(random_state%uniform()*size(x,1))
  end do
  centers=x(ids,:)
  do r=1,n_clusters
   do c=1,size(x,2)
    if(kind==0)then
     centers(r,c)=centers(r,c)+.125_dp*(r+c)
    else
     centers(r,c)=centers(r,c)+.05_dp*random_state%normal()
    end if
   end do
  end do
  calls=calls+1
  trace(calls,1)=size(x,1);trace(calls,2:4)=sum(x,dim=1);trace(calls,5:7)=x(1,:)
  trace(calls,8:13)=reshape(centers,[6])
 end function
 function initialize_csr(x,n_clusters,random_state)result(centers)
  type(csr_matrix),intent(in)::x
  integer,intent(in)::n_clusters
  type(legacy_random_state),intent(inout)::random_state
  real(dp),allocatable::centers(:,:),dense(:,:)
  dense=x%to_dense();centers=initialize(dense,n_clusters,random_state)
 end function
end program
