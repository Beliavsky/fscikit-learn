program test_kmeans_state
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:kmeans,k_means,kmeans_result,bisecting_kmeans
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(kmeans)::model,repeat
 type(bisecting_kmeans)::tree,tree_repeat
 type(kmeans_result)::result
 type(legacy_random_state)::rng,replay,before
 type(csr_matrix)::sparse
 real(dp)::x(31,3),w(31),ignored
 real(dp),allocatable::dist(:,:)
 integer,allocatable::labels(:),global_before(:),global_after(:)
 integer::i,algorithm
 do i=1,31
  x(i,:)=[sin(real(i,dp)),cos(.7_dp*i),sin(.37_dp*i)]+mod(i,3)*3._dp
 end do
 w=[(1._dp+mod(i,4),i=1,31)];w(1)=0;sparse=csr_from_dense(x)
 call random_seed(size=i);allocate(global_before(i),global_after(i));call random_seed(get=global_before)
 do algorithm=0,1
  model=kmeans(n_clusters=3,n_init=3,max_iter=5,random_state=17)
  if(algorithm==1)model%algorithm='elkan'
  repeat=model;call rng%seed(17);call model%fit(x,sample_weight=w,random_state_stream=rng);call repeat%fit(x,sample_weight=w)
  call require(all(model%cluster_centers_==repeat%cluster_centers_),'integer and shared first KMeans fit agree')
  call rng%seed(7);ignored=rng%normal();replay=rng
  labels=model%fit_predict(sparse,w,rng);result=k_means(sparse,3,sample_weight=w,n_init=3,max_iter=5,algorithm=model%algorithm,random_state_stream=replay)
  call require(all(labels==result%labels).and.all(model%cluster_centers_==result%centers),'CSR public/functional shared state')
  call same_state(rng,replay)
  dist=model%fit_transform(x,w,rng);call repeat%fit(x,sample_weight=w,random_state_stream=replay)
  call require(all(dist==repeat%transform(x)),'fit_transform forwards shared state');call same_state(rng,replay)
  model%initial_centers=x(:3,:);before=rng
  call model%fit(sparse,sample_weight=w,random_state_stream=rng);call same_state(rng,before)
  call model%fit(x,init_centers=x(:3,:),sample_weight=w,random_state_stream=rng);call same_state(rng,before)
  tree=bisecting_kmeans(n_clusters=3,n_init=3,max_iter=5,random_state=17)
  if(algorithm==1)tree%algorithm='elkan'
  tree_repeat=tree;call rng%seed(17);call tree%fit(x,w,rng);call tree_repeat%fit(x,w)
  call require(all(tree%cluster_centers_==tree_repeat%cluster_centers_),'integer and shared first bisecting fit agree')
  call rng%seed(7);ignored=rng%normal();replay=rng
  labels=tree%fit_predict(sparse,w,rng);call tree_repeat%fit(sparse,w,replay)
  call require(all(labels==tree_repeat%labels_),'bisecting fit_predict shared state');call same_state(rng,replay)
  dist=tree%fit_transform(x,w,rng);call tree_repeat%fit(x,w,replay)
  call require(all(dist==tree_repeat%transform(x)),'bisecting fit_transform shared state');call same_state(rng,replay)
  tree%n_clusters=1;before=rng;call tree%fit(sparse,w,rng);call same_state(rng,before)
 end do
 call random_seed(get=global_after);call require(all(global_before==global_after),'shared KMeans preserves global Fortran RNG')
 print '(a)','KMeans shared state native passed'
contains
 subroutine same_state(a,b)
  type(legacy_random_state),intent(in)::a,b
  type(legacy_random_state)::ra,rb
  real(dp)::va,vb
  integer::j
  ra=a;rb=b
  do j=1,5
   va=ra%normal();vb=rb%normal();call require(va==vb,'cached Gaussian state agrees')
  end do
  do j=1,630
   call require(ra%raw_uint32()==rb%raw_uint32(),'complete MT19937 block agrees')
  end do
 end subroutine
end program
