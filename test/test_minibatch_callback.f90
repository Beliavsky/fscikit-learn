program test_minibatch_callback
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:mini_batch_kmeans
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(mini_batch_kmeans)::model,other
 type(csr_matrix)::sx
 type(legacy_random_state)::rng,replay
 real(dp)::x(48,3),w(48),ignored
 real(dp),allocatable::dist(:,:)
 integer,allocatable::labels(:),global_before(:),global_after(:)
 integer::i,calls,received_rows
 character(40)::action
 do i=1,48
  x(i,:)=[sin(real(i,dp)),cos(.7_dp*i),sin(.37_dp*i)]+mod(i,3)*3._dp
 end do
 w=1;w(1:48:7)=0;sx=csr_from_dense(x);calls=0;received_rows=0
 call get_command_argument(1,action)
 model=mini_batch_kmeans(n_clusters=3,n_init=0,max_iter=2,batch_size=8,init_size=12,init='callable',reassignment_ratio=0._dp)
 model%init_callback=>initialize;model%init_csr_callback=>initialize_csr
 if(len_trim(action)>0)then
  select case(trim(action))
  case('dense_shape','dense_nonfinite');call model%fit(x)
  case('csr_shape','csr_nonfinite');call model%fit(sx)
  case('dense_missing');nullify(model%init_callback);call model%fit(x)
  case('csr_missing');nullify(model%init_csr_callback);call model%fit(sx)
  case('dense_conflict');model%initial_centers=x(:3,:);call model%fit(x)
  case('csr_conflict');model%initial_centers=x(:3,:);call model%fit(sx)
  case('dense_partial_shape');call model%partial_fit(x)
  case('csr_partial_nonfinite');call model%partial_fit(sx)
  case default;call require(.false.,'unknown minibatch callback guard')
  end select
  call require(.false.,'invalid MiniBatchKMeans callback unexpectedly accepted')
 end if
 call random_seed(size=i);allocate(global_before(i),global_after(i));call random_seed(get=global_before)
 call rng%seed(7);ignored=rng%normal();replay=rng;other=model
 call model%fit(x,w,rng)
 call require(calls==3.and.received_rows==36,'MiniBatch auto callable makes three subsampled initialization calls')
 calls=0;received_rows=0;call other%fit(x,w,replay)
 call require(all(model%cluster_centers_==other%cluster_centers_),'copied MiniBatch callback reproduces fit');call same_state(rng,replay)
 model=mini_batch_kmeans(n_clusters=3,n_init=5,batch_size=8,init_size=12,init='callable',reassignment_ratio=0._dp)
 model%init_callback=>initialize;model%init_csr_callback=>initialize_csr;other=model;calls=0;received_rows=0
 call model%partial_fit(sx,w,rng);call other%partial_fit(sx,w,replay)
 call require(calls==2.and.received_rows==24,'first partial_fit calls initializer once regardless of n_init')
 call same_state(rng,replay);calls=0
 nullify(model%init_callback,model%init_csr_callback)
 call model%partial_fit(x,w,rng);call other%partial_fit(x,w,replay)
 call require(calls==0.and.all(model%cluster_centers_==other%cluster_centers_),'fitted partial_fit does not consult initializer pointers')
 call same_state(rng,replay)
 model=other;model%max_iter=2;other%max_iter=2
 labels=model%fit_predict(x,w,rng);call other%fit(x,w,replay)
 call require(all(labels==other%labels_),'MiniBatch callable fit_predict forwarding');call same_state(rng,replay)
 dist=model%fit_transform(sx,w,rng);call other%fit(sx,w,replay)
 call require(all(dist==other%transform(sx)),'MiniBatch callable CSR fit_transform forwarding');call same_state(rng,replay)
 call random_seed(get=global_after);call require(all(global_before==global_after),'MiniBatch callable leaves global RNG unchanged')
 print '(a)','MiniBatch callable initializer native passed'
contains
 function initialize(x,n_clusters,random_state)result(centers)
  real(dp),intent(in)::x(:,:)
  integer,intent(in)::n_clusters
  type(legacy_random_state),intent(inout)::random_state
  real(dp),allocatable::centers(:,:)
  integer::r,c
  calls=calls+1;received_rows=received_rows+size(x,1);centers=x(:n_clusters,:)
  do r=1,n_clusters
   do c=1,size(x,2);centers(r,c)=centers(r,c)+.01_dp*random_state%normal();end do
  end do
  if(action=='dense_shape'.or.action=='csr_shape'.or.action=='dense_partial_shape')centers=x(:n_clusters-1,:)
  if(action=='dense_nonfinite'.or.action=='csr_nonfinite'.or.action=='csr_partial_nonfinite')centers(1,1)=ieee_value(0._dp,ieee_quiet_nan)
 end function
 function initialize_csr(x,n_clusters,random_state)result(centers)
  type(csr_matrix),intent(in)::x
  integer,intent(in)::n_clusters
  type(legacy_random_state),intent(inout)::random_state
  real(dp),allocatable::centers(:,:),dense(:,:)
  dense=x%to_dense();centers=initialize(dense,n_clusters,random_state)
 end function
 subroutine same_state(a,b)
  type(legacy_random_state),intent(in)::a,b
  type(legacy_random_state)::ra,rb
  real(dp)::va,vb
  integer::j
  ra=a;rb=b
  do j=1,5
   va=ra%normal();vb=rb%normal();call require(va==vb,'MiniBatch callback cached normal state')
  end do
  do j=1,630
   call require(ra%raw_uint32()==rb%raw_uint32(),'MiniBatch callback MT19937 state')
  end do
 end subroutine
end program
