program test_ridge_signed_lsqr
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:ridge
 use sklearn_ridge_solver,only:ridge_regression,ridge_solver_options,ridge_solution
 use sklearn_sparse,only:csr_from_dense
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
 use,intrinsic::ieee_exceptions
 implicit none
 type(ridge)::model
 type(ridge_solver_options)::options
 type(ridge_solution)::solution
 real(dp)::x(24,4),w(24),q(7,4),maximum=0
 real(dp),allocatable::y(:,:),alpha(:),prediction(:,:),coefficient(:,:),intercept(:),expected(:)
 integer,allocatable::iterations(:)
 integer::api,storage,rank,outputs,penalties,center,limit,kind,cases,c,u,n,i,groups=0,nans=0
 logical::modes(size(ieee_all)),after_modes(size(ieee_all)),flags(size(ieee_all)),after_flags(size(ieee_all))
 character(512)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
   options%solver='lsqr';options%max_iter=3
   call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
   solution=ridge_regression(reshape([1._dp,2._dp],[2,1]),[1._dp,2._dp],.7_dp,options,[-1._dp,2._dp])
   call ieee_get_halting_mode(ieee_all,after_modes);call ieee_get_flag(ieee_all,after_flags)
   call require(all(after_modes.eqv.modes).and.all(after_flags.eqv.flags),'functional LSQR IEEE restoration')
   call require(all(ieee_is_nan(solution%coefficients)),'signed LSQR preserves Source NaN coefficients')
   print *,'signed LSQR native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
   read(u,*)api,storage,rank,outputs,penalties,center,limit,kind
   if(allocated(y))deallocate(y);if(allocated(alpha))deallocate(alpha)
   allocate(y(24,outputs),alpha(merge(outputs,1,penalties==1)))
   read(u,*)x;read(u,*)y;read(u,*)w;read(u,*)q;read(u,*)alpha
   model=ridge();model%solver='lsqr';model%max_iter=limit;model%tol=1.e-12_dp;model%fit_intercept=center==1
   model%alpha=alpha(1);if(penalties==1)model%alpha_per_target=alpha
   options%solver='lsqr';options%max_iter=limit;options%tol=1.e-12_dp
   if(mod(c,2)==0)call ieee_set_flag(ieee_underflow,.true.)
   call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
   if(api==0)then
     if(storage==0)then
       if(rank==1)then
         call model%fit(x,y(:,1),w)
       else
         call model%fit(x,y,w)
       end if
     else
       if(rank==1)then
         call model%fit(csr_from_dense(x),y(:,1),w)
       else
         call model%fit(csr_from_dense(x),y,w)
       end if
     end if
   else
     if(storage==0)then
       if(rank==1)then
         if(penalties==1)then
           solution=ridge_regression(x,y(:,1),alpha,options,w)
         else
           solution=ridge_regression(x,y(:,1),alpha(1),options,w)
         end if
       else
         if(penalties==1)then
           solution=ridge_regression(x,y,alpha,options,w)
         else
           solution=ridge_regression(x,y,alpha(1),options,w)
         end if
       end if
     else
       if(rank==1)then
         if(penalties==1)then
           solution=ridge_regression(csr_from_dense(x),y(:,1),alpha,options,w)
         else
           solution=ridge_regression(csr_from_dense(x),y(:,1),alpha(1),options,w)
         end if
       else
         if(penalties==1)then
           solution=ridge_regression(csr_from_dense(x),y,alpha,options,w)
         else
           solution=ridge_regression(csr_from_dense(x),y,alpha(1),options,w)
         end if
       end if
     end if
   end if
   call ieee_get_halting_mode(ieee_all,after_modes);call ieee_get_flag(ieee_all,after_flags)
   if(.not.(all(after_modes.eqv.modes).and.all(after_flags.eqv.flags)))print *,'IEEE state case',c,api,storage,rank,outputs,penalties,center,limit,kind,modes,after_modes,flags,after_flags
   call require(all(after_modes.eqv.modes).and.all(after_flags.eqv.flags),'signed LSQR fit restores IEEE state')
   if(api==0)then
     coefficient=model%coef_matrix_;intercept=model%intercepts_;iterations=model%n_iter_
     prediction=model%predict_matrix(q)
   else
     coefficient=solution%coefficients;intercept=solution%intercept;iterations=solution%n_iter
     prediction=matmul(q,transpose(coefficient))
   end if
   call check(reshape(coefficient,[size(coefficient)]));call check(intercept)
   call check(real(iterations,dp));call check(reshape(prediction,[size(prediction)]))
 end do
 print *,'signed LSQR Source passed',cases,groups,maximum,nans
contains
 subroutine check(a)
   real(dp),intent(in)::a(:)
   real(dp)::error
   read(u,*)n;call require(n==size(a),'signed LSQR comparison shape')
   if(allocated(expected))deallocate(expected);allocate(expected(n));read(u,*)expected;error=0
   do i=1,n
     if(ieee_is_nan(expected(i)))then
       call require(ieee_is_nan(a(i)),'signed LSQR NaN mask');nans=nans+1
     else
       call require(ieee_is_finite(a(i)),'signed LSQR unexpected nonfinite')
       error=max(error,abs(a(i)-expected(i))/(1+abs(expected(i))))
     end if
   end do
   if(error>3.e-8_dp)print *,'signed LSQR case',c,api,storage,rank,outputs,penalties,center,limit,kind,error
   call require(error<3.e-8_dp,'signed LSQR Source mismatch');maximum=max(maximum,error);groups=groups+1
 end subroutine
end program
