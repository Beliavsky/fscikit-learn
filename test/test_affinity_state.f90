program test_affinity_state
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:affinity_propagation,affinity_propagation_result
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(affinity_propagation)::model,other
 type(affinity_propagation_result)::result
 type(csr_matrix)::sx
 type(legacy_random_state)::rng,replay,before
 real(dp)::x(9,2),s(9,9),ignored
 integer,allocatable::labels(:),global_before(:),global_after(:)
 integer::i,j
 do i=1,9
  x(i,:)=[sin(real(i,dp)),cos(.7_dp*i)]+mod(i,3)*3._dp
 end do
 do i=1,9
  do j=1,9
   s(i,j)=-sum((x(i,:)-x(j,:))**2)
  end do
 end do
 sx=csr_from_dense(x)
 call random_seed(size=i);allocate(global_before(i),global_after(i));call random_seed(get=global_before)
 model%random_state=17;other=model;call rng%seed(17)
 call model%fit(x,rng);call other%fit(x)
 call require(all(model%affinity_matrix_==other%affinity_matrix_),'affinity integer and streamed first fit agree')
 call require(all(model%labels_==other%labels_),'affinity integer labels agree')
 call rng%seed(7);ignored=rng%normal();replay=rng
 labels=model%fit_predict(sx,rng);call other%fit(sx,replay)
 call require(all(labels==other%labels_),'affinity CSR fit_predict forwards state');call same_state(rng,replay)
 labels=model%fit_predict(x,rng);call other%fit(x,replay)
 call require(all(labels==other%labels_),'affinity dense fit_predict forwards state');call same_state(rng,replay)
 model%affinity='precomputed';model%preference_values=[-5._dp]
 result=affinity_propagation(s,-5._dp,random_state_stream=rng);call model%fit(s,replay)
 call require(all(result%labels==model%labels_),'affinity scalar functional state');call same_state(rng,replay)
 result=affinity_propagation(s,[-5._dp],random_state_stream=rng);call model%fit(s,replay)
 call require(all(result%labels==model%labels_),'affinity vector functional state');call same_state(rng,replay)
 before=rng;s=-1
 do i=1,9;s(i,i)=0;end do
 call model%fit(s,rng);call same_state(rng,before)
 call require(model%n_iter_==0,'equal affinity shortcut consumes no draws')
 result=affinity_propagation(reshape([0._dp],[1,1]),random_state_stream=rng)
 call same_state(rng,before);call require(result%n_iter==0,'single sample consumes no draws')
 call random_seed(get=global_after);call require(all(global_before==global_after),'affinity stream leaves global RNG unchanged')
 print '(a)','Affinity shared state native passed'
contains
 subroutine same_state(a,b)
  type(legacy_random_state),intent(in)::a,b
  type(legacy_random_state)::ra,rb
  real(dp)::va,vb
  integer::k
  ra=a;rb=b
  do k=1,5
   va=ra%normal();vb=rb%normal();call require(va==vb,'affinity normal state')
  end do
  do k=1,630
   call require(ra%raw_uint32()==rb%raw_uint32(),'affinity MT19937 state')
  end do
 end subroutine
end program
