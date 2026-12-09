program test_minibatch_state
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:mini_batch_kmeans
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(mini_batch_kmeans)::model,repeat
 type(legacy_random_state)::rng,replay,before,private_replay
 type(csr_matrix)::sparse
 real(dp)::x(48,3),w(48),ignored
 real(dp),allocatable::dist(:,:)
 integer,allocatable::labels(:),global_before(:),global_after(:)
 integer::i
 do i=1,48
  x(i,:)=[sin(real(i,dp)),cos(.7_dp*i),sin(.37_dp*i)]+mod(i,3)*3._dp
 end do
 w=1;w(1:48:7)=0;sparse=csr_from_dense(x)
 call random_seed(size=i);allocate(global_before(i),global_after(i));call random_seed(get=global_before)
 model=mini_batch_kmeans(n_clusters=3,max_iter=3,batch_size=8,n_init=3,random_state=17,reassignment_ratio=.5_dp)
 repeat=model;call rng%seed(17);call model%fit(x,w,rng);call repeat%fit(x,w)
 call require(all(model%cluster_centers_==repeat%cluster_centers_).and.all(model%counts_==repeat%counts_),'integer and shared initial minibatch fit agree')
 call rng%seed(7);ignored=rng%normal();replay=rng
 call model%partial_fit(sparse,w,rng);call repeat%partial_fit(sparse,w,replay)
 call require(all(model%cluster_centers_==repeat%cluster_centers_),'shared partial_fit reproduces centers');call same_state(rng,replay)
 ! Omitting the external argument continues the last partial_fit cache and
 ! leaves the caller-owned value alone.
 before=rng;call model%partial_fit(x,w);call repeat%partial_fit(x,w,replay)
 call require(all(model%cluster_centers_==repeat%cluster_centers_).and.all(model%counts_==repeat%counts_),'cached partial_fit continues supplied state')
 call same_state(rng,before);private_replay=replay
 ! fit uses an independent local stream and does not overwrite the partial
 ! cache; later omitted updates continue the saved private generator.
 call rng%seed(31);replay=rng
 dist=model%fit_transform(sparse,w,rng);call repeat%fit(sparse,w,replay)
 call require(all(dist==repeat%transform(sparse)),'CSR fit_transform forwards state');call same_state(rng,replay)
 call model%partial_fit(x,w);call repeat%partial_fit(x,w,private_replay)
 call require(all(model%cluster_centers_==repeat%cluster_centers_),'fit preserves an existing partial-fit cache')
 call rng%seed(19);replay=rng
 labels=model%fit_predict(x,w,rng);call repeat%fit(x,w,replay)
 call require(all(labels==repeat%labels_),'fit_predict forwards minibatch shared state');call same_state(rng,replay)
 call random_seed(get=global_after);call require(all(global_before==global_after),'MiniBatch shared state leaves global RNG unchanged')
 print '(a)','MiniBatch shared state native passed'
contains
 subroutine same_state(a,b)
  type(legacy_random_state),intent(in)::a,b
  type(legacy_random_state)::ra,rb
  real(dp)::va,vb
  integer::j
  ra=a;rb=b
  do j=1,5
   va=ra%normal();vb=rb%normal();call require(va==vb,'MiniBatch cached normal state')
  end do
  do j=1,630
   call require(ra%raw_uint32()==rb%raw_uint32(),'MiniBatch MT19937 state')
  end do
 end subroutine
end program
