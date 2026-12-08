program test_ridge_signed_solvers
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:ridge
 use sklearn_ridge_solver,only:ridge_regression,ridge_solver_options,ridge_solution
 use sklearn_sparse,only:csr_from_dense
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan,ieee_is_negative
 use,intrinsic::ieee_exceptions
 implicit none
 type(ridge)::model
 type(ridge_solver_options)::options
 type(ridge_solution)::solution
 real(dp)::maximum=0
 real(dp),allocatable::x(:,:),w(:),q(:,:)
 real(dp),allocatable::y(:,:),alpha(:),prediction(:,:),coefficient(:,:),intercept(:),expected(:)
 integer,allocatable::iterations(:)
 integer::rows,columns,api,storage,rank,outputs,penalties,center,limit,kind,positive,accepted,cases,c,u,n,i,groups=0,nans=0
 logical::modes(size(ieee_all)),after_modes(size(ieee_all)),flags(size(ieee_all)),after_flags(size(ieee_all))
 character(16)::solver
 character(512)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
   options%solver='sparse_cg';options%max_iter=3
   call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
   solution=ridge_regression(reshape([1._dp,2._dp],[2,1]),[1._dp,2._dp],.7_dp,options,[-1._dp,2._dp])
   call ieee_get_halting_mode(ieee_all,after_modes);call ieee_get_flag(ieee_all,after_flags)
   call require(all(after_modes.eqv.modes).and.all(after_flags.eqv.flags),'functional LSQR IEEE restoration')
   call require(all(ieee_is_nan(solution%coefficients)),'signed Ridge preserves Source NaN coefficients')
   options%solver='lbfgs';options%positive=.true.
   solution=ridge_regression(reshape([1._dp,2._dp],[2,1]),[1._dp,2._dp],.7_dp,options,[-1._dp,2._dp])
   call require(all(solution%coefficients==0),'signed positive Ridge preserves Source zero coefficients')
   print *,'signed Ridge native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
   read(u,*)rows,columns,api,storage,rank,outputs,penalties,center,limit,kind,positive,accepted
   read(u,*)solver
   if(allocated(y))deallocate(y);if(allocated(alpha))deallocate(alpha)
   if(allocated(x))deallocate(x,w,q)
   allocate(x(rows,columns),w(rows),q(7,columns),y(rows,outputs),alpha(merge(outputs,1,penalties==1)))
   read(u,*)x;read(u,*)y;read(u,*)w;read(u,*)q;read(u,*)alpha
   model=ridge();model%solver=solver;model%max_iter=limit;model%tol=1.e-8_dp;model%fit_intercept=center==1;model%positive=positive==1;model%random_state=17
   model%alpha=alpha(1);if(penalties==1)model%alpha_per_target=alpha
   options%solver=solver;options%max_iter=limit;options%tol=1.e-8_dp;options%positive=positive==1;options%random_state=17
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
   call require(accepted==1,'Source-rejected signed Ridge fit accepted')
   call ieee_get_halting_mode(ieee_all,after_modes);call ieee_get_flag(ieee_all,after_flags)
   if(.not.(all(after_modes.eqv.modes).and.all(after_flags.eqv.flags)))print *,'IEEE state case',c,api,storage,rank,outputs,penalties,center,limit,kind,trim(solver),positive,modes,after_modes,flags,after_flags
   call require(all(after_modes.eqv.modes).and.all(after_flags.eqv.flags),'signed Ridge fit restores IEEE state')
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
 print *,'signed Ridge Source passed',cases,groups,maximum,nans
contains
 subroutine check(a)
   real(dp),intent(in)::a(:)
   real(dp)::error
   read(u,*)n;call require(n==size(a),'signed Ridge comparison shape')
   if(allocated(expected))deallocate(expected);allocate(expected(n));read(u,*)expected;error=0
   do i=1,n
     if(ieee_is_nan(expected(i)))then
       call require(ieee_is_nan(a(i)),'signed Ridge NaN mask');nans=nans+1
     else if(.not.ieee_is_finite(expected(i)))then
       call require(.not.ieee_is_finite(a(i)).and..not.ieee_is_nan(a(i)),'signed Ridge infinity mask')
       call require(ieee_is_negative(a(i)).eqv.ieee_is_negative(expected(i)),'signed Ridge infinity sign')
     else
       call require(ieee_is_finite(a(i)),'signed Ridge unexpected nonfinite')
       error=max(error,abs(a(i)-expected(i))/(1+abs(expected(i))))
     end if
   end do
   if(error>3.e-8_dp)print *,'signed Ridge case',c,api,storage,rank,outputs,penalties,center,limit,kind,error
   call require(error<3.e-8_dp,'signed Ridge Source mismatch');maximum=max(maximum,error);groups=groups+1
 end subroutine
end program
