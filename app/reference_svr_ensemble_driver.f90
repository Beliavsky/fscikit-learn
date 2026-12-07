program reference_svr_ensemble_driver
 use sklearn_common,only:dp
 use sklearn_svm,only:svr,nu_svr,linear_svr
 use sklearn_voting,only:voting_regressor,voting_estimator
 use sklearn_bagging,only:bagging_regressor
 use sklearn_base_dispatch,only:regression,train_regressor
 implicit none
 type(svr)::epsilon_model
 type(nu_svr)::nu_model
 type(linear_svr)::linear_model
 type(voting_regressor)::voting
 type(voting_estimator),allocatable::members(:)
 type(bagging_regressor)::bagging
 class(*),allocatable::base
 real(dp),allocatable::x(:,:),q(:,:),y(:),weights(:),used_weights(:),prediction(:),train(:),components(:,:),features(:,:),samples(:,:),empty(:,:)
 integer::n,p,m,kind,family,weighted,kernel,feature_drop,seed,ios,i,nf,ns
 integer,allocatable::seeds(:)
 allocate(empty(0,0))
 do
  read(*,*,iostat=ios)n,p,m,kind,family,weighted,kernel,feature_drop,seed
  if(ios<0)exit
  if(ios/=0)error stop 'invalid SVM ensemble header'
  allocate(x(n,p),q(m,p),y(n),weights(n));read(*,*)x;read(*,*)q;read(*,*)y;read(*,*)weights
  if(allocated(used_weights))deallocate(used_weights)
  if(weighted==1)used_weights=weights
  epsilon_model=svr();nu_model=nu_svr();linear_model=linear_svr()
  epsilon_model%c=1.3_dp;epsilon_model%gamma=.3_dp;epsilon_model%tol=1.e-6_dp;epsilon_model%max_iter=200;epsilon_model%epsilon=.07_dp
  nu_model%c=1.3_dp;nu_model%gamma=.3_dp;nu_model%tol=1.e-6_dp;nu_model%max_iter=200;nu_model%nu=.3_dp
  linear_model%c=1.3_dp;linear_model%tol=1.e-6_dp;linear_model%max_iter=200;linear_model%epsilon=.07_dp;linear_model%random_state=17
  if(kernel==1)then;epsilon_model%kernel='precomputed';nu_model%kernel='precomputed';end if
  if(allocated(base))deallocate(base)
  select case(kind)
  case(0);allocate(base,source=epsilon_model)
  case(1);allocate(base,source=nu_model)
  case(2);allocate(base,source=linear_model)
  end select
  call train_regressor(base,x,2*y+1,used_weights)
  if(family==0)then
   voting=voting_regressor();allocate(members(2));members(1)%name='a';members(2)%name='b'
   allocate(members(1)%estimator,source=base);allocate(members(2)%estimator,source=base)
   select type(t=>members(2)%estimator)
   type is(svr);t%c=.7_dp
   type is(nu_svr);t%c=.7_dp
   type is(linear_svr);t%c=.7_dp
   end select
   voting%weights=[.3_dp,.7_dp];call voting%fit(x,y,members,used_weights)
   prediction=voting%predict(q);train=voting%predict(x);components=voting%transform(q)
   call emit(reshape(prediction,[m,1]));call emit(reshape(train,[n,1]));call emit(components);call emit(empty);call emit(empty)
   if(allocated(seeds))deallocate(seeds)
   allocate(seeds(2));seeds=-1;if(kind==2)seeds=17
   write(*,'(*(i0,1x))')seeds
   deallocate(members)
  else
   bagging=bagging_regressor();bagging%n_estimators=3;bagging%random_state=seed;bagging%max_samples_fraction=.8_dp
   if(feature_drop==1)bagging%max_features=3
   call bagging%fit(x,y,base,used_weights)
   prediction=bagging%predict(q);train=bagging%predict(x);nf=bagging%max_features_;ns=bagging%max_samples_
   if(allocated(components))deallocate(components)
   if(allocated(features))deallocate(features)
   if(allocated(samples))deallocate(samples)
   if(allocated(seeds))deallocate(seeds)
   allocate(components(m,3),features(3,nf),samples(3,ns),seeds(3));seeds=-1
   do i=1,3
    components(:,i)=regression(bagging%estimators_(i)%estimator,q(:,bagging%estimators_features_(i)%values))
    features(i,:)=real(bagging%estimators_features_(i)%values-1,dp);samples(i,:)=real(bagging%estimators_samples_(i)%values-1,dp)
    select type(t=>bagging%estimators_(i)%estimator)
    type is(linear_svr);seeds(i)=t%random_state
    end select
   end do
   call emit(reshape(prediction,[m,1]));call emit(reshape(train,[n,1]));call emit(components);call emit(features);call emit(samples)
   write(*,'(*(i0,1x))')seeds
  end if
  deallocate(x,q,y,weights)
 end do
 contains
 subroutine emit(a)
 real(dp),intent(in)::a(:,:)
 write(*,'(*(i0,1x))')shape(a)
 write(*,'(*(es25.17e3,1x))')reshape(transpose(a),[size(a)])
 end subroutine
end program
