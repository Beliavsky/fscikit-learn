program test_bicluster_streams
 use sklearn,only:dp,make_biclusters,make_checkerboard
 use sklearn_common,only:require
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(legacy_random_state)::r,s
 real(dp),allocatable::x(:,:),y(:,:)
 logical,allocatable::rows(:,:),cols(:,:),r2(:,:),c2(:,:)
 real(dp)::discard,left,right
 integer::i,seed
 call r%seed(42);discard=r%normal();s=r
 call make_biclusters([3,4],1,x,rows,cols,random_state=-1,random_state_stream=r)
 discard=s%uniform()
 do i=3,2,-1
  seed=s%integer_index(i)
 end do
 do i=4,2,-1
  seed=s%integer_index(i)
 end do
 left=r%normal();right=s%normal()
 call require(left==right,'bicluster generation and shuffling borrow one stream and preserve Gaussian cache')
 s=r
 call make_checkerboard([7,3],[2,3],x,rows,cols,noise=.25_dp,random_state_stream=r)
 call make_checkerboard([7,3],[2,3],y,r2,c2,noise=.25_dp,random_state_stream=s)
 call require(all(x==y).and.all(rows.eqv.r2).and.all(cols.eqv.c2),'checkerboard pair stream reproducibility')
 left=r%normal();right=s%normal();call require(left==right,'checkerboard pair stream tails')
 s=r
 call make_checkerboard([0,0],2,x,rows,cols,shuffle=.false.,random_state_stream=r)
 do i=1,4
  discard=s%uniform()
 end do
 left=r%normal();right=s%normal();call require(left==right,'empty checkerboard still draws each block constant')
 print *,'Bicluster generator borrowed streams: PASS'
end program
