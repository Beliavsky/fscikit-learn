program test_kmeans_callback
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:kmeans,k_means,kmeans_result
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(kmeans)::model,other
 type(kmeans_result)::result
 type(csr_matrix)::sx
 type(legacy_random_state)::rng,replay
 real(dp)::x(21,3),w(21),ignored
 integer,allocatable::labels(:),global_before(:),global_after(:)
 integer::i,calls
 character(40)::action
 do i=1,21
  x(i,:)=[sin(real(i,dp)),cos(.7_dp*i),sin(.37_dp*i)]+mod(i,3)*3._dp
 end do
 w=1;w(1:21:7)=0;sx=csr_from_dense(x);calls=0
 call get_command_argument(1,action)
 model=kmeans(n_clusters=3,n_init=0,max_iter=4,init='callable')
 model%init_callback=>initialize;model%init_csr_callback=>initialize_csr
 if(len_trim(action)>0)then
  select case(trim(action))
  case('dense_shape','dense_nonfinite');call model%fit(x)
  case('csr_shape','csr_nonfinite');call model%fit(sx)
  case('dense_missing');nullify(model%init_callback);call model%fit(x)
  case('csr_missing');nullify(model%init_csr_callback);call model%fit(sx)
  case('fixed_conflict');call model%fit(x,init_centers=x(:3,:))
  case('functional_missing');result=k_means(x,3,init='callable')
  case('functional_csr_missing');result=k_means(sx,3,init='callable')
  case default;call require(.false.,'unknown callback guard')
  end select
  call require(.false.,'invalid KMeans callback unexpectedly accepted')
 end if
 call random_seed(size=i);allocate(global_before(i),global_after(i));call random_seed(get=global_before)
 call rng%seed(7);ignored=rng%normal();replay=rng;other=model
 call model%fit(x,sample_weight=w,random_state_stream=rng)
 call require(calls==10.and.model%n_init_effective_==10,'callable auto initialization runs ten callbacks')
 calls=0
 result=k_means(x,3,sample_weight=w,init='callable',n_init=0,max_iter=4,random_state_stream=replay,init_callback=initialize)
 call require(calls==10.and.all(result%centers==model%cluster_centers_),'functional dense callable matches estimator')
 call same_state(rng,replay)
 calls=0;model%n_init=3;other%n_init=3
 labels=model%fit_predict(sx,w,rng);call other%fit(sx,sample_weight=w,random_state_stream=replay)
 call require(calls==6.and.all(labels==other%labels_),'CSR callable fit_predict and copied pointers')
 call same_state(rng,replay)
 result=k_means(sx,3,init='callable',n_init=1,init_csr_callback=initialize_csr)
 call require(result%n_init==1,'CSR functional callback accepts a procedure directly')
 call random_seed(get=global_after);call require(all(global_before==global_after),'callable KMeans leaves global RNG unchanged')
 print '(a)','KMeans callable initializer native passed'
contains
 function initialize(x,n_clusters,random_state)result(centers)
  real(dp),intent(in)::x(:,:)
  integer,intent(in)::n_clusters
  type(legacy_random_state),intent(inout)::random_state
  real(dp),allocatable::centers(:,:)
  integer::r,c
  calls=calls+1
  call require(maxval(abs(sum(x,dim=1)/size(x,1)))<1e-12_dp,'dense initializer receives centered working data')
  centers=x(:n_clusters,:)
  do r=1,n_clusters
   do c=1,size(x,2);centers(r,c)=centers(r,c)+.01_dp*random_state%normal();end do
  end do
  if(action=='dense_shape')centers=x(:n_clusters-1,:)
  if(action=='dense_nonfinite')centers(1,1)=ieee_value(0._dp,ieee_quiet_nan)
 end function
 function initialize_csr(x,n_clusters,random_state)result(centers)
  type(csr_matrix),intent(in)::x
  integer,intent(in)::n_clusters
  type(legacy_random_state),intent(inout)::random_state
  real(dp),allocatable::centers(:,:),dense(:,:)
  integer::r,c
  calls=calls+1;dense=x%to_dense();centers=dense(:n_clusters,:)
  do r=1,n_clusters
   do c=1,x%n_cols;centers(r,c)=centers(r,c)+.01_dp*random_state%normal();end do
  end do
  if(action=='csr_shape')centers=dense(:n_clusters-1,:)
  if(action=='csr_nonfinite')centers(1,1)=ieee_value(0._dp,ieee_quiet_nan)
 end function
 subroutine same_state(a,b)
  type(legacy_random_state),intent(in)::a,b
  type(legacy_random_state)::ra,rb
  real(dp)::va,vb
  integer::j
  ra=a;rb=b
  do j=1,5
   va=ra%normal();vb=rb%normal();call require(va==vb,'callable KMeans cached normal state')
  end do
  do j=1,630
   call require(ra%raw_uint32()==rb%raw_uint32(),'callable KMeans MT19937 state')
  end do
 end subroutine
end program
