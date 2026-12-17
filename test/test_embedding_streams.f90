program test_embedding_streams
 use sklearn_tree_embedding,only:random_trees_embedding
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix
 implicit none
 type(random_trees_embedding)::model
 type(legacy_random_state)::stream,expected,before
 type(csr_matrix)::encoded
 real(dp)::x(19,3),w(19),discard,target(19)
 real(dp),allocatable::dense(:,:)
 integer::i,j,stage,n,old,ignored,seed,nt
 do j=1,3
  do i=1,19
   x(i,j)=sin(real(i*j,dp))
  end do
 end do
 w=1;w(1)=0
 call stream%seed(42);call expected%seed(42)
 discard=stream%normal();discard=expected%normal()
 model%random_state=-1;model%warm_start=.true.
 do stage=1,4
  n=19;old=0
  select case(stage)
  case(1);nt=2
  case(2);nt=5;old=2
  case(3);nt=5;old=5;n=11
  case(4);nt=3;model%warm_start=.false.
  end select
  model%n_estimators=nt
  do i=1,n
   target(i)=expected%uniform()
  end do
  if(nt>old)then
   do i=1,old
    ignored=expected%integer_index(2147483647)
   end do
   do i=old+1,nt
    seed=expected%integer_index(2147483647)-1
   end do
  end if
  select case(stage)
  case(1);dense=model%fit_transform(x,w,random_state=stream)
  case(2);call model%fit(x,w,random_state=stream)
  case(3);encoded=model%fit_transform_csr(x(:n,:),w(:n),random_state=stream)
  case(4);encoded=model%fit_transform_csr(x,w,random_state=stream)
  end select
  call require(all(model%random_target_==target(:n)),'embedding shared target draws')
  call require(model%n_added_==nt-old,'embedding warm growth count')
  if(nt>old)call require(model%estimator_seeds_(nt)==seed,'embedding target/seed shared order')
  call require(stream%raw_uint32()==expected%raw_uint32(),'embedding exact stream position')
  before=stream;dense=model%transform(x(:n,:));encoded=model%transform_csr(x(:n,:))
  call require(stream%normal()==before%normal(),'embedding queries preserve Gaussian cache and stream')
  discard=expected%normal()
 end do
 print *,'Embedding shared target/seed stream, warm no-growth and cold reset: PASS'
end program
