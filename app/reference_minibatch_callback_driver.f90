program reference_minibatch_callback_driver
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use sklearn_cluster,only:mini_batch_kmeans
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 implicit none
 type(mini_batch_kmeans)::model
 type(csr_matrix)::sx,sq
 type(legacy_random_state)::rng,probe
 real(dp)::base(48,3),query(5,3),weights(48),qw(5),discard,normals(5),ratio,trace(3,16)
 real(dp),allocatable::x(:,:),w(:),dist(:,:),extra(:,:)
 integer,allocatable::extra_labels(:),predict(:),ids(:)
 integer(int64)::seed,raw(630)
 integer::method,sequence,layout,compute,runs,batch,prime,stage,operation,storage,qs,i,ios,start,initial_size,calls
 do
  read(*,*,iostat=ios)method,sequence,layout,compute,runs,batch,initial_size,seed,prime
  if(ios<0)exit
  call require(ios==0,'invalid MiniBatch shared-state request')
  read(*,*)base;read(*,*)query;read(*,*)weights;read(*,*)qw
  ratio=.1_dp;if(sequence==0)ratio=.5_dp
  model=mini_batch_kmeans(n_clusters=3,max_iter=2,batch_size=batch,n_init=runs,init_size=initial_size, &
   reassignment_ratio=ratio,max_no_improvement=-1,compute_labels=compute==1,init='callable')
  model%init_callback=>initialize;model%init_csr_callback=>initialize_csr
  call seed_legacy_uint32(rng,seed);if(prime==1)discard=rng%normal()
  do stage=1,5
   calls=0;trace=0
   operation=0
   if(sequence==1)then
    select case(stage)
    case(1);operation=1
    case(3);operation=2
    case(5);operation=1;if(compute==1)operation=3
    end select
   else if(sequence==2)then
    if(stage==2)operation=1
    if(stage==4)operation=2
   end if
   if(operation==0)then
    start=mod((stage-1)*9,37);ids=[(start+i,i=1,12)]
   else
    ids=[(i,i=1,48)]
   end if
   x=base(ids,:)*(1+real(stage-1,dp)*.07_dp);w=weights(ids)
   storage=0
   if(layout==1)storage=1
   if(layout==2)storage=mod(stage+1,2)
   if(layout==3)storage=mod(stage,2)
   qs=mod(stage+layout,2);sx=csr_from_dense(x);sq=csr_from_dense(query)
   if(storage==0)then
    select case(operation)
    case(0);call model%partial_fit(x,w,rng)
    case(1);call model%fit(x,w,rng)
    case(2);extra=model%fit_transform(x,w,rng)
    case(3);extra_labels=model%fit_predict(x,w,rng)
    end select
   else
    select case(operation)
    case(0);call model%partial_fit(sx,w,rng)
    case(1);call model%fit(sx,w,rng)
    case(2);extra=model%fit_transform(sx,w,rng)
    case(3);extra_labels=model%fit_predict(sx,w,rng)
    end select
   end if
   i=0;if(allocated(model%labels_))i=size(model%labels_)
   print *,model%n_features_in_,model%n_steps_,model%n_iter_,merge(1,0,model%has_inertia_),i,calls
   print *,model%cluster_centers_;print *,model%counts_
   if(allocated(model%labels_))then
    print *,model%labels_
   else
    print *
   end if
   if(model%has_inertia_)then
    print *,model%inertia_
   else
    print *
   end if
   if(qs==0)then
    predict=model%predict(query);dist=model%transform(query);ratio=model%score(query,qw)
   else
    predict=model%predict(sq);dist=model%transform(sq);ratio=model%score(sq,qw)
   end if
   print *,predict;print *,dist;print *,ratio
   if(allocated(extra_labels))then
    print *,extra_labels;deallocate(extra_labels)
   else
    print *
   end if
   if(allocated(extra))then
    print *,extra;deallocate(extra)
   else
    print *
   end if
   print *,trace(:calls,:)
   probe=rng
   do i=1,5
    normals(i)=probe%normal()
   end do
   do i=1,630
    raw(i)=probe%raw_uint32()
   end do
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
   if(method==1)ids(r)=random_state%integer_index(size(x,1))
   if(method==2)ids(r)=1+int(random_state%uniform()*size(x,1))
  end do
  centers=x(ids,:)
  do r=1,n_clusters
   do c=1,size(x,2)
    if(method==0)then
     centers(r,c)=centers(r,c)+.125_dp*(r+c)
    else
     centers(r,c)=centers(r,c)+.05_dp*random_state%normal()
    end if
   end do
  end do
  calls=calls+1
  trace(calls,1)=size(x,1);trace(calls,2:4)=sum(x,dim=1);trace(calls,5:7)=x(1,:)
  trace(calls,8:16)=reshape(centers,[9])
 end function
 function initialize_csr(x,n_clusters,random_state)result(centers)
  type(csr_matrix),intent(in)::x
  integer,intent(in)::n_clusters
  type(legacy_random_state),intent(inout)::random_state
  real(dp),allocatable::centers(:,:),dense(:,:)
  dense=x%to_dense();centers=initialize(dense,n_clusters,random_state)
 end function
end program
