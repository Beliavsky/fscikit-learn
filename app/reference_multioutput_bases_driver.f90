program reference_multioutput_bases_driver
 use sklearn_common,only:dp
 use sklearn_linear_model,only:elastic_net,lasso,elastic_net_cv,lasso_cv
 use sklearn_svm,only:svr,nu_svr,linear_svr
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 use sklearn_multioutput,only:multi_output_regressor,regressor_chain
 implicit none
 type(elastic_net)::enet
 type(lasso)::lasso_model
 type(elastic_net_cv)::enet_cv
 type(lasso_cv)::lasso_cv_model
 type(svr)::epsilon_model
 type(nu_svr)::nu_model
 type(linear_svr)::linear_model
 type(multi_output_regressor),target::independent
 type(regressor_chain),target::chain
 class(*),allocatable::base
 class(*),pointer::head
 type(csr_matrix)::x,q
 real(dp),allocatable::xd(:,:),qd(:,:),y(:,:),w(:),weights(:),data(:),prediction(:,:),train(:,:),coef(:)
 integer,allocatable::ptr(:),col(:),order(:),support(:)
 integer::n,p,m,k,nz,nq,kind,graph,inp,query,weighted,ordering,cv,limit,variant,prefit,refits,ios,i,fit
 real(dp)::bias,parameters(2),scores(2)
 do
  read(*,*,iostat=ios)n,p,m,k,nz,nq,kind,graph,inp,query,weighted,ordering,cv,limit,variant,prefit,refits
  if(ios<0)exit
  if(ios/=0)error stop 'invalid multioutput bases header'
  allocate(ptr(n+1),col(nz),data(nz));read(*,*)ptr;read(*,*)col;read(*,*)data
  x=csr_from_arrays(n,p,ptr,col,data);deallocate(ptr,col,data)
  allocate(ptr(m+1),col(nq),data(nq));read(*,*)ptr;read(*,*)col;read(*,*)data
  q=csr_from_arrays(m,p,ptr,col,data);deallocate(ptr,col,data)
  allocate(y(n,k),w(n));read(*,*)y;read(*,*)w
  if(allocated(weights))deallocate(weights)
  if(weighted==1)weights=w
  xd=x%to_dense();qd=q%to_dense()
  if(allocated(base))deallocate(base)
  select case(kind)
  case(0);allocate(base,source=enet)
  case(1);allocate(base,source=lasso_model)
  case(2);allocate(base,source=enet_cv)
  case(3);allocate(base,source=lasso_cv_model)
  case(4);allocate(base,source=epsilon_model)
  case(5);allocate(base,source=nu_model)
  case(6);allocate(base,source=linear_model)
  end select
  select type(t=>base)
  class is(elastic_net)
   t%alpha=.03_dp;t%l1_ratio=.4_dp;t%max_iter=limit;t%tol=1.e-8_dp;t%warm_start=.true.;t%random_state=17
   if(variant==1)t%selection='random'
   select type(t)
   class is(elastic_net_cv)
    t%cv=3;t%alphas=[.3_dp,.03_dp,.003_dp];t%l1_ratios=[.4_dp,.8_dp];t%precompute='false'
   end select
   if(prefit==1)then
    if(inp==0)then;call t%fit(xd,2*y(:,1)+1,weights)
    else;call t%fit(x,2*y(:,1)+1,weights);end if
   end if
  type is(svr)
   t%c=1.3_dp;t%epsilon=.07_dp;t%max_iter=limit;t%tol=1.e-6_dp;t%gamma=.3_dp
   if(variant==1)t%kernel='linear'
   if(variant==2)t%kernel='precomputed'
  type is(nu_svr)
   t%c=1.3_dp;t%nu=.3_dp;t%max_iter=limit;t%tol=1.e-6_dp;t%gamma=.3_dp
   if(variant==1)t%kernel='linear'
   if(variant==2)t%kernel='precomputed'
  type is(linear_svr)
   t%c=1.3_dp;t%epsilon=.07_dp;t%max_iter=limit;t%tol=1.e-6_dp;t%random_state=17
   if(variant==1)then;t%loss='squared_epsilon_insensitive';t%dual='false';end if
  end select
  if(prefit==1.and.kind>=4)then
   select type(t=>base)
   type is(svr)
    if(inp==0)then;call t%fit(xd,2*y(:,1)+1,weights)
    else;call t%fit(x,2*y(:,1)+1,weights);end if
   type is(nu_svr)
    if(inp==0)then;call t%fit(xd,2*y(:,1)+1,weights)
    else;call t%fit(x,2*y(:,1)+1,weights);end if
   type is(linear_svr)
    if(inp==0)then;call t%fit(xd,2*y(:,1)+1,weights)
    else;call t%fit(x,2*y(:,1)+1,weights);end if
   end select
  end if
  independent=multi_output_regressor();chain=regressor_chain()
  if(allocated(order))deallocate(order)
  order=[(i,i=1,k)]
  if(ordering==1)chain%order=[(i,i=k,1,-1)]
  if(ordering==2)chain%random_order=.true.
  chain%random_state=17;chain%cv=cv
  do fit=1,refits
   if(graph==0)then
    if(inp==0)then;call independent%fit(xd,y,base,weights)
    else;call independent%fit(x,y,base,weights);end if
   else
    if(inp==0)then;call chain%fit(xd,y,base,weights)
    else;call chain%fit(x,y,base,weights);end if
   end if
  end do
  if(graph==1)order=chain%order_
  if(query==0)then
   if(graph==0)then
    prediction=independent%predict(qd);train=independent%predict(xd);scores=[independent%score(xd,y),independent%score(xd,y,w)]
   else
    prediction=chain%predict(qd);train=chain%predict(xd);scores=[chain%score(xd,y),chain%score(xd,y,w)]
   end if
  else
   if(graph==0)then
    prediction=independent%predict(q);train=independent%predict(x);scores=[independent%score(x,y),independent%score(x,y,w)]
   else
    prediction=chain%predict(q);train=chain%predict(x);scores=[chain%score(x,y),chain%score(x,y,w)]
   end if
  end if
  write(*,'(*(i0,1x))')order-1
  do i=1,k
   if(graph==0)then;head=>independent%estimators_(i)%estimator_
   else;head=>chain%estimators_(i)%estimator_;end if
   if(allocated(support))deallocate(support)
   select type(t=>head)
   class is(elastic_net)
    coef=t%coef_;bias=t%intercept_;parameters=[t%alpha,t%l1_ratio];allocate(support(0))
    select type(t)
    class is(elastic_net_cv);parameters=[t%alpha_,t%l1_ratio_]
    end select
    write(*,'(*(i0,1x))')t%n_features_in_,t%n_iter_,-1,0
   type is(svr)
    coef=t%dual_coef_;bias=t%intercept_;parameters=[t%gamma_,t%c];support=t%support_-1
    write(*,'(*(i0,1x))')t%n_features_in_,t%n_iter_,t%fit_status_,size(support)
   type is(nu_svr)
    coef=t%dual_coef_;bias=t%intercept_;parameters=[t%gamma_,t%c];support=t%support_-1
    write(*,'(*(i0,1x))')t%n_features_in_,t%n_iter_,t%fit_status_,size(support)
   type is(linear_svr)
    coef=t%coef_;bias=t%intercept_;parameters=[t%epsilon,t%c];allocate(support(0))
    write(*,'(*(i0,1x))')t%n_features_in_,t%n_iter_,-1,0
   end select
   write(*,'(*(i0,1x))')support
   write(*,'(i0)')size(coef)
   write(*,'(*(es25.17e3,1x))')coef
   write(*,'(*(es25.17e3,1x))')bias,parameters
  end do
  call emit(prediction);call emit(train);write(*,'(*(es25.17e3,1x))')scores
  deallocate(y,w)
 end do
 contains
 subroutine emit(a)
 real(dp),intent(in)::a(:,:)
 write(*,'(*(i0,1x))')shape(a)
 write(*,'(*(es25.17e3,1x))')reshape(transpose(a),[size(a)])
 end subroutine
end program
