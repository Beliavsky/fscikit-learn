program test_ridge_classifier_solver_search
 use sklearn_common,only:dp,require
 use sklearn_ridge_classification,only:ridge_classifier,ridge_classifier_cv
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 use sklearn_base_dispatch,only:seed_base
 use sklearn_parameter_space,only:parameter_set,param
 implicit none
 type(ridge_classifier)::a,b
 type(ridge_classifier_cv)::cv
 type(parameter_set)::p
 real(dp)::x(18,3)
 integer::y(18),i
 do i=1,18
  x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(i,dp)/18]
  y(i)=mod(i,2)
 enddo
 a%solver='lsqr';a%tol=1.e-8_dp;a%max_iter=70;a%random_state=19;a%copy_x=.false.
 call a%fit(x,y);b=a;call reset_search_clone(b)
 call require(b%solver==a%solver.and.b%tol==a%tol.and.b%max_iter==70.and.b%random_state==19.and..not.b%copy_x,'clone preserves solver constructor controls')
 call require(.not.allocated(b%coef_).and..not.allocated(b%classes_).and..not.allocated(b%n_iter_).and.b%solver_=='','clone clears fitted solver metadata')
 call b%fit(x,y);call require(all(a%coef_==b%coef_),'fresh clone refits identically')
 allocate(p%items(6))
 p%items(1)%name='solver';p%items(1)%value=param('lbfgs')
 p%items(2)%name='positive';p%items(2)%value=param(.true.)
 p%items(3)%name='tol';p%items(3)%value=param(1.e-7_dp)
 p%items(4)%name='max_iter';p%items(4)%value=param(250)
 p%items(5)%name='random_state';p%items(5)%value=param(11)
 p%items(6)%name='copy_X';p%items(6)%value=param(.false.)
 call set_search_params(b,p);call b%fit(x,y)
 call require(b%solver_=='lbfgs'.and.b%positive.and.all(b%coef_>=0),'typed search forwards positive solver controls')
 deallocate(p%items);allocate(p%items(2))
 p%items(1)%name='max_iter';p%items(1)%value=param()
 p%items(2)%name='random_state';p%items(2)%value=param()
 call set_search_params(b,p)
 call require(b%max_iter==-1.and.b%random_state==0,'typed None restores optional controls')
 call seed_base(b,19);call require(b%random_state==418903645,'Source ensemble seed propagation')
 call seed_base(cv,19);call require(cv%random_state==0,'CV does not acquire unsupported base solver seed')
 print *,'Classifier solver constructor cloning, clean fitted state and typed parameters passed'
end program
