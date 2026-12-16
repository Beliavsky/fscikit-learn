program test_bandwidth_streams
 use sklearn,only:dp,estimate_bandwidth
 use sklearn_common,only:require
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(legacy_random_state)::r,s
 real(dp)::x(31,2),original(31,2),discard,value,left,right
 integer::i,draw
 do i=1,31
  x(i,:)=[sin(real(i,dp)),cos(real(i,dp))]
 end do
 original=x;call r%seed(42);discard=r%normal();s=r
 value=estimate_bandwidth(x,random_state=-1,random_state_stream=r)
 left=r%normal();right=s%normal();call require(left==right,'no subsampling consumes no RNG draws')
 value=estimate_bandwidth(x,n_samples=1,random_state_stream=r)
 call require(value==0,'single sampled row bandwidth is zero')
 do i=31,2,-1
  draw=s%integer_index(i)
 end do
 left=r%normal();right=s%normal();call require(left==right,'one-row sample still permutes the whole input')
 value=estimate_bandwidth(x,n_samples=40,random_state_stream=r)
 do i=31,2,-1
  draw=s%integer_index(i)
 end do
 left=r%normal();right=s%normal();call require(left==right,'oversized subsample still consumes a full permutation')
 call require(value>0.and.all(x==original),'bandwidth retains caller features')
 print *,'Bandwidth borrowed streams: PASS'
end program
