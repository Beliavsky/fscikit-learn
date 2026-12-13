program reference_linear_svr_shared_rng_driver
 use sklearn,only:dp,linear_svr,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(legacy_random_state)::rng
 type(linear_svr)::base
 real(dp),allocatable::x(:,:),y(:),w(:),weight(:)
 integer::n,p,dual,storage,weighted,i,j,k,u,unused
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)n,p,dual,storage,weighted
 allocate(x(n,p),y(n),w(n));do i=1,n;read(u,*)x(i,:),y(i),w(i);enddo;close(u)
 if(weighted==1)weight=w
 base%c=2;base%epsilon=.05_dp;base%tol=1.e-8_dp;base%max_iter=3
 base%loss='squared_epsilon_insensitive';base%dual=merge('true ','false',dual==1)
 call rng%seed(41);do i=1,5;unused=rng%integer_index(2147483647);enddo
 do k=1,2
 if(storage==0)then
 call base%fit(x,y,weight,rng)
 else
 call base%fit(csr_from_dense(x),y,weight,rng)
 endif
 write(*,'(*(es25.16e3,1x))')base%coef_,base%intercept_
 write(*,'(i0)')base%n_iter_
 enddo
 do j=1,4;write(*,'(i0)')rng%integer_index(2147483647)-1;enddo
end program
