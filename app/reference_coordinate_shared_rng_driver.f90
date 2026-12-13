program reference_coordinate_shared_rng_driver
 use sklearn,only:dp,enet_path,lasso_path,coordinate_path_options,coordinate_path_result,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(legacy_random_state)::rng
 type(coordinate_path_options)::options
 type(coordinate_path_result)::fit
 real(dp),allocatable::x(:,:),y(:,:)
 integer::n,p,alias,storage,selection,precompute,i,j,k,u,unused
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)n,p,alias,storage,selection,precompute
 allocate(x(n,p),y(n,2));do i=1,n;read(u,*)x(i,:),y(i,:);enddo;close(u)
 options%l1_ratio=.4_dp;options%selection=merge('random','cyclic',selection==1)
 options%precompute=merge('true ','false',precompute==1);options%tol=0;options%max_iter=3
 call rng%seed(41);do i=1,5;unused=rng%integer_index(2147483647);enddo
 do k=1,2
 if(alias==0)then
 select case(storage)
 case(0);fit=enet_path(x,y(:,1),options,[.05_dp,.01_dp],rng_state=rng)
 case(1);fit=enet_path(csr_from_dense(x),y(:,1),options,[.05_dp,.01_dp],rng_state=rng)
 case(2);fit=enet_path(x,y,options,[.05_dp,.01_dp],rng_state=rng)
 end select
 else
 select case(storage)
 case(0);fit=lasso_path(x,y(:,1),options,[.05_dp,.01_dp],rng_state=rng)
 case(1);fit=lasso_path(csr_from_dense(x),y(:,1),options,[.05_dp,.01_dp],rng_state=rng)
 case(2);fit=lasso_path(x,y,options,[.05_dp,.01_dp],rng_state=rng)
 end select
 endif
 write(*,'(*(es25.16e3,1x))')fit%coefficients,fit%dual_gaps
 write(*,'(*(i0,1x))')fit%n_iter
 enddo
 do j=1,4;write(*,'(i0)')rng%integer_index(2147483647)-1;enddo
end program
