program test_bisecting_callback
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:bisecting_kmeans
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(bisecting_kmeans)::model,other
 type(csr_matrix)::sx
 type(legacy_random_state)::rng,replay,before
 real(dp)::x(48,3),w(48),ignored,child_mean
 real(dp),allocatable::dist(:,:)
 integer,allocatable::labels(:),global_before(:),global_after(:)
 integer::i,calls
 character(40)::action
 do i=1,48
  x(i,:)=[sin(real(i,dp)),cos(.7_dp*i),sin(.37_dp*i)]+mod(i,3)*3._dp
 end do
 w=1;w(1:48:7)=0;sx=csr_from_dense(x);calls=0;child_mean=0
 call get_command_argument(1,action)
 model=bisecting_kmeans(n_clusters=5,n_init=3,max_iter=8,init='callable')
 model%init_callback=>initialize;model%init_csr_callback=>initialize_csr
 if(len_trim(action)>0)then
  select case(trim(action))
  case('dense_shape','dense_width','dense_nonfinite');call model%fit(x)
  case('csr_shape','csr_width','csr_nonfinite');call model%fit(sx)
  case('dense_missing');nullify(model%init_callback);call model%fit(x)
  case('csr_missing');nullify(model%init_csr_callback);call model%fit(sx)
  case default;call require(.false.,'unknown bisecting callback guard')
  end select
  call require(.false.,'invalid BisectingKMeans callback unexpectedly accepted')
 end if
 call random_seed(size=i);allocate(global_before(i),global_after(i));call random_seed(get=global_before)
 call rng%seed(7);ignored=rng%normal();replay=rng;other=model
 call model%fit(x,w,rng)
 call require(calls==12.and.child_mean>0,'binary initializer called for every restart and child subset')
 calls=0;call other%fit(x,w,replay)
 call require(all(model%cluster_centers_==other%cluster_centers_),'copied bisecting callback reproduces centers');call same_state(rng,replay)
 calls=0
 labels=model%fit_predict(sx,w,rng);call other%fit(sx,w,replay)
 call require(calls==24.and.all(labels==other%labels_),'CSR bisecting callable fit_predict forwarding');call same_state(rng,replay)
 dist=model%fit_transform(x,w,rng);call other%fit(x,w,replay)
 call require(all(dist==other%transform(x)),'dense bisecting callable fit_transform forwarding');call same_state(rng,replay)
 model%n_clusters=1;calls=0;before=rng;call model%fit(sx,w,rng)
 call require(calls==0.and.model%node_count_==1,'one-cluster fit never invokes callable');call same_state(rng,before)
 call random_seed(get=global_after);call require(all(global_before==global_after),'bisecting callback leaves global RNG unchanged')
 print '(a)','Bisecting callable initializer native passed'
contains
 function initialize(x,n_clusters,random_state)result(centers)
  real(dp),intent(in)::x(:,:)
  integer,intent(in)::n_clusters
  type(legacy_random_state),intent(inout)::random_state
  real(dp),allocatable::centers(:,:)
  integer::r,c
  calls=calls+1;call require(n_clusters==2,'every callback is asked for two centers')
  child_mean=max(child_mean,maxval(abs(sum(x,dim=1)/size(x,1))))
  centers=x([minloc(x(:,1),dim=1),maxloc(x(:,1),dim=1)],:)
  do r=1,2
   do c=1,size(x,2);centers(r,c)=centers(r,c)+.01_dp*random_state%normal();end do
  end do
  if(action=='dense_shape'.or.action=='csr_shape')centers=centers(:1,:)
  if(action=='dense_width'.or.action=='csr_width')centers=centers(:,:2)
  if(action=='dense_nonfinite'.or.action=='csr_nonfinite')centers(1,1)=ieee_value(0._dp,ieee_quiet_nan)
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
   va=ra%normal();vb=rb%normal();call require(va==vb,'bisecting callback cached normal state')
  end do
  do j=1,630
   call require(ra%raw_uint32()==rb%raw_uint32(),'bisecting callback MT19937 state')
  end do
 end subroutine
end program
