program reference_ridge_shared_rng_driver
 use sklearn,only:dp,csr_from_dense
 use sklearn_ridge_solver,only:ridge_regression,ridge_solver_options,ridge_solution
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(legacy_random_state)::rng
 type(ridge_solver_options)::options
 type(ridge_solution)::fit
 real(dp),allocatable::x(:,:),y(:,:),alpha(:),w(:),weight(:)
 integer::n,p,kind,form,storage,alpha_array,weighted,i,j,k,u,unused,t
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)n,p,kind,form,storage,alpha_array,weighted
 t=1;if(form==2)t=2
 allocate(x(n,p),y(n,t),w(n));do i=1,n;read(u,*)x(i,:),y(i,:),w(i);enddo;close(u)
 alpha=[.025_dp];if(t==2)alpha=[.025_dp,.04_dp]
 if(weighted==1)weight=w
 options%solver=merge('saga','sag ',kind==1);options%max_iter=3;options%tol=0
 call rng%seed(41);do i=1,5;unused=rng%integer_index(2147483647);enddo
 do k=1,2
 if(storage==0)then
 if(form==0)then
 if(alpha_array==0)then
 fit=ridge_regression(x,y(:,1),alpha(1),options,weight,rng)
 else
 fit=ridge_regression(x,y(:,1),alpha,options,weight,rng)
 endif
 else
 if(alpha_array==0)then
 fit=ridge_regression(x,y,alpha(1),options,weight,rng)
 else
 fit=ridge_regression(x,y,alpha,options,weight,rng)
 endif
 endif
 else
 if(form==0)then
 if(alpha_array==0)then
 fit=ridge_regression(csr_from_dense(x),y(:,1),alpha(1),options,weight,rng)
 else
 fit=ridge_regression(csr_from_dense(x),y(:,1),alpha,options,weight,rng)
 endif
 else
 if(alpha_array==0)then
 fit=ridge_regression(csr_from_dense(x),y,alpha(1),options,weight,rng)
 else
 fit=ridge_regression(csr_from_dense(x),y,alpha,options,weight,rng)
 endif
 endif
 endif
 write(*,'(*(es25.16e3,1x))')fit%coefficients
 write(*,'(*(i0,1x))')fit%n_iter
 enddo
 do j=1,4;write(*,'(i0)')rng%integer_index(2147483647)-1;enddo
end program
