program test_mds_random_state
 use sklearn_common,only:dp,require
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_smacof,only:smacof,smacof_result
 use sklearn_mds,only:mds
 implicit none
 type(legacy_random_state)::rng,control
 type(smacof_result)::a,b
 type(mds)::model
 real(dp)::d(4,4),init(4,2),v
 real(dp),allocatable::z(:,:)
 integer::i,j
 do i=1,4
  do j=1,4;d(i,j)=abs(real(i-j,dp));end do
  init(i,:)=[real(i,dp),real(mod(i,2),dp)]
 end do
 call rng%seed(42)
 a=smacof(d,random_state=rng,n_init=3,max_iter=5)
 b=smacof(d,random_state=42,n_init=3,max_iter=5)
 call require(maxval(abs(a%embedding-b%embedding))==0._dp,'borrowed and integer first fit match')
 control=rng
 a=smacof(d,random_state=rng,n_init=3,max_iter=5,init=init,normalized_stress=.false.)
 call require(rng%raw_uint32()==control%raw_uint32(),'explicit init consumes no borrowed randomness')
 call rng%seed(42);call control%seed(42)
 model%dissimilarity='precomputed';model%n_init=3;model%max_iter=5
 z=model%fit_transform(d,random_state=rng)
 b=smacof(d,random_state=control,n_init=3,max_iter=5)
 call require(maxval(abs(z-b%embedding))==0._dp,'MDS forwards borrowed random state')
 call require(rng%raw_uint32()==control%raw_uint32(),'MDS borrowed state advances identically')
 call model%fit(d,init=init,random_state=rng)
 print *,'SMACOF and MDS borrowed random states PASS'
end program
