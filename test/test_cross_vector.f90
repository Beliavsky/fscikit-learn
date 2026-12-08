program test_cross_vector
 use sklearn_common,only:dp,require
 use sklearn_cross_decomposition,only:pls_regression,pls_canonical,cca,pls_svd
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
 implicit none
 class(*),allocatable::model,owned
 real(dp)::x(32,4),q(7,4),weights(7),maximum=0
 real(dp),allocatable::y(:,:),z(:,:),a(:,:),b(:,:),before(:,:),v(:),expected(:)
 integer::family,k,scale,algorithm,rank,outputs,workflow,seed,weight_mode,accepted,cases,c,u,n,i,groups=0,nans=0
 character(512)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
   call smoke();print *,'cross vector native passed';stop
 end if
 if(trim(arg)=='vector_width')then
   call vector_guard();error stop 'joint vector prediction accepted'
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
   read(u,*)family,k,scale,algorithm,rank,outputs,workflow,seed,weight_mode,accepted
   if(allocated(y))deallocate(y);allocate(y(32,outputs));read(u,*)x;read(u,*)y;read(u,*)q;read(u,*)weights
   if(allocated(model))deallocate(model)
   select case(family)
   case(0);allocate(pls_regression::model)
   case(1);allocate(pls_canonical::model)
   case(2);allocate(cca::model)
   case(3);allocate(pls_svd::model)
   end select
   select type(m=>model)
   type is(pls_regression)
     m%n_components=k;m%scale=scale==1
     m%tol=1.e-10_dp;m%max_iter=2000
     if(algorithm==1)m%algorithm='svd'
     if(workflow==0)then
       if(rank==1)then
         call m%fit(x,y(:,1))
       else
         call m%fit(x,y)
       end if
       z=m%transform(x)
     else
       if(rank==1)then
         z=m%fit_transform(x,y(:,1))
       else
         z=m%fit_transform(x,y)
       end if
     end if
     call require(accepted==1,'Source-rejected cross fit accepted')
     call check(reshape(z,[size(z)]),'training X scores')
     if(outputs==1)then
       a=m%transform_y(y(:,1))
     else
       a=m%transform_y(y)
     end if
     call check(reshape(a,[size(a)]),'training Y scores')
     z=m%transform(q);call check(reshape(z,[size(z)]),'query X scores')
     if(outputs==1)then
       b=m%transform_y(y(:7,1))
     else
       b=m%transform_y(y(:7,:))
     end if
     call check(reshape(b,[size(b)]),'query Y scores')
     call check(reshape(m%x_weights_,[size(m%x_weights_)]),'X weights')
     call check(reshape(m%y_weights_,[size(m%y_weights_)]),'Y weights')
     call check(reshape(m%x_rotations_,[size(m%x_rotations_)]),'X rotations')
     call check(reshape(m%y_rotations_,[size(m%y_rotations_)]),'Y rotations')
     call check(real([m%n_features_in_,m%n_targets_,m%training_dim_],dp),'fit metadata',.true.)
     call check(reshape(m%coef_,[size(m%coef_)]),'coefficients');call check(m%intercept_,'intercepts')
     call check(real(m%n_iter_,dp),'iterations',.true.)
     a=m%predict(q);call check(reshape(a,[size(a)]),'prediction')
     if(rank==1)then
       call check([m%score(q,y(:7,1)),m%score(q,y(:7,1),weights)],'vector scores')
     else
       call check([m%score(q,y(:7,:)),m%score(q,y(:7,:),weights)],'matrix scores')
     end if
     if(outputs==1)then
       v=m%predict_vector(q);call check(v,'vector prediction')
       call check([m%score(q,reshape(y(:7,1),[7,1]),weights),m%score(q,y(:7,1),weights)],'alternate score ranks')
     end if
     a=m%inverse_transform(z);call check(reshape(a,[size(a)]),'X inverse')
     a=m%inverse_transform_y(b);call check(reshape(a,[size(a)]),'Y inverse')
     before=m%transform(q)
     if(allocated(owned))deallocate(owned);allocate(owned,source=m)
     m%n_components=1;call m%fit(x,y(:,1)+100)
   type is(pls_canonical)
     m%n_components=k;m%scale=scale==1
     m%tol=1.e-10_dp;m%max_iter=2000
     if(algorithm==1)m%algorithm='svd'
     if(workflow==0)then
       if(rank==1)then
         call m%fit(x,y(:,1))
       else
         call m%fit(x,y)
       end if
       z=m%transform(x)
     else
       if(rank==1)then
         z=m%fit_transform(x,y(:,1))
       else
         z=m%fit_transform(x,y)
       end if
     end if
     call require(accepted==1,'Source-rejected cross fit accepted')
     call check(reshape(z,[size(z)]),'training X scores')
     if(outputs==1)then
       a=m%transform_y(y(:,1))
     else
       a=m%transform_y(y)
     end if
     call check(reshape(a,[size(a)]),'training Y scores')
     z=m%transform(q);call check(reshape(z,[size(z)]),'query X scores')
     if(outputs==1)then
       b=m%transform_y(y(:7,1))
     else
       b=m%transform_y(y(:7,:))
     end if
     call check(reshape(b,[size(b)]),'query Y scores')
     call check(reshape(m%x_weights_,[size(m%x_weights_)]),'X weights')
     call check(reshape(m%y_weights_,[size(m%y_weights_)]),'Y weights')
     call check(reshape(m%x_rotations_,[size(m%x_rotations_)]),'X rotations')
     call check(reshape(m%y_rotations_,[size(m%y_rotations_)]),'Y rotations')
     call check(real([m%n_features_in_,m%n_targets_,m%training_dim_],dp),'fit metadata',.true.)
     call check(reshape(m%coef_,[size(m%coef_)]),'coefficients');call check(m%intercept_,'intercepts')
     call check(real(m%n_iter_,dp),'iterations',.true.)
     a=m%predict(q);call check(reshape(a,[size(a)]),'prediction')
     if(rank==1)then
       call check([m%score(q,y(:7,1)),m%score(q,y(:7,1),weights)],'vector scores')
     else
       call check([m%score(q,y(:7,:)),m%score(q,y(:7,:),weights)],'matrix scores')
     end if
     if(outputs==1)then
       v=m%predict_vector(q);call check(v,'vector prediction')
       call check([m%score(q,reshape(y(:7,1),[7,1]),weights),m%score(q,y(:7,1),weights)],'alternate score ranks')
     end if
     a=m%inverse_transform(z);call check(reshape(a,[size(a)]),'X inverse')
     a=m%inverse_transform_y(b);call check(reshape(a,[size(a)]),'Y inverse')
     before=m%transform(q)
     if(allocated(owned))deallocate(owned);allocate(owned,source=m)
     m%n_components=1;call m%fit(x,y(:,1)+100)
   type is(cca)
     m%n_components=k;m%scale=scale==1
     m%tol=1.e-10_dp;m%max_iter=2000
     if(algorithm==1)m%algorithm='svd'
     if(workflow==0)then
       if(rank==1)then
         call m%fit(x,y(:,1))
       else
         call m%fit(x,y)
       end if
       z=m%transform(x)
     else
       if(rank==1)then
         z=m%fit_transform(x,y(:,1))
       else
         z=m%fit_transform(x,y)
       end if
     end if
     call require(accepted==1,'Source-rejected cross fit accepted')
     call check(reshape(z,[size(z)]),'training X scores')
     if(outputs==1)then
       a=m%transform_y(y(:,1))
     else
       a=m%transform_y(y)
     end if
     call check(reshape(a,[size(a)]),'training Y scores')
     z=m%transform(q);call check(reshape(z,[size(z)]),'query X scores')
     if(outputs==1)then
       b=m%transform_y(y(:7,1))
     else
       b=m%transform_y(y(:7,:))
     end if
     call check(reshape(b,[size(b)]),'query Y scores')
     call check(reshape(m%x_weights_,[size(m%x_weights_)]),'X weights')
     call check(reshape(m%y_weights_,[size(m%y_weights_)]),'Y weights')
     call check(reshape(m%x_rotations_,[size(m%x_rotations_)]),'X rotations')
     call check(reshape(m%y_rotations_,[size(m%y_rotations_)]),'Y rotations')
     call check(real([m%n_features_in_,m%n_targets_,m%training_dim_],dp),'fit metadata',.true.)
     call check(reshape(m%coef_,[size(m%coef_)]),'coefficients');call check(m%intercept_,'intercepts')
     call check(real(m%n_iter_,dp),'iterations',.true.)
     a=m%predict(q);call check(reshape(a,[size(a)]),'prediction')
     if(rank==1)then
       call check([m%score(q,y(:7,1)),m%score(q,y(:7,1),weights)],'vector scores')
     else
       call check([m%score(q,y(:7,:)),m%score(q,y(:7,:),weights)],'matrix scores')
     end if
     if(outputs==1)then
       v=m%predict_vector(q);call check(v,'vector prediction')
       call check([m%score(q,reshape(y(:7,1),[7,1]),weights),m%score(q,y(:7,1),weights)],'alternate score ranks')
     end if
     a=m%inverse_transform(z);call check(reshape(a,[size(a)]),'X inverse')
     a=m%inverse_transform_y(b);call check(reshape(a,[size(a)]),'Y inverse')
     before=m%transform(q)
     if(allocated(owned))deallocate(owned);allocate(owned,source=m)
     m%n_components=1;call m%fit(x,y(:,1)+100)
   type is(pls_svd)
     m%n_components=k;m%scale=scale==1
     if(workflow==0)then
       if(rank==1)then
         call m%fit(x,y(:,1))
       else
         call m%fit(x,y)
       end if
       z=m%transform(x)
     else
       if(rank==1)then
         z=m%fit_transform(x,y(:,1))
       else
         z=m%fit_transform(x,y)
       end if
     end if
     call require(accepted==1,'Source-rejected cross fit accepted')
     call check(reshape(z,[size(z)]),'training X scores')
     if(outputs==1)then
       a=m%transform_y(y(:,1))
     else
       a=m%transform_y(y)
     end if
     call check(reshape(a,[size(a)]),'training Y scores')
     z=m%transform(q);call check(reshape(z,[size(z)]),'query X scores')
     if(outputs==1)then
       b=m%transform_y(y(:7,1))
     else
       b=m%transform_y(y(:7,:))
     end if
     call check(reshape(b,[size(b)]),'query Y scores')
     call check(reshape(m%x_weights_,[size(m%x_weights_)]),'X weights')
     call check(reshape(m%y_weights_,[size(m%y_weights_)]),'Y weights')
     call check(reshape(m%x_rotations_,[size(m%x_rotations_)]),'X rotations')
     call check(reshape(m%y_rotations_,[size(m%y_rotations_)]),'Y rotations')
     call check(real([m%n_features_in_,m%n_targets_,m%training_dim_],dp),'fit metadata',.true.)
     before=m%transform(q)
     if(allocated(owned))deallocate(owned);allocate(owned,source=m)
     m%n_components=1;call m%fit(x,y(:,1)+100)
   end select
   select type(m=>owned)
   type is(pls_regression);a=m%transform(q)
   type is(pls_canonical);a=m%transform(q)
   type is(cca);a=m%transform(q)
   type is(pls_svd);a=m%transform(q)
   end select
   call require(maxval(abs(a-before))<1.e-12_dp,'owned cross estimator refit')
 end do
 close(u);print *,'cross vector Source passed',cases,groups,maximum,nans
contains
 subroutine check(a,name,exact)
   real(dp),intent(in)::a(:)
   character(*),intent(in)::name
   logical,optional,intent(in)::exact
   real(dp)::error
   read(u,*)n;call require(n==size(a),'cross vector reference shape '//name)
   if(allocated(expected))deallocate(expected);allocate(expected(n));read(u,*)expected;error=0
   do i=1,n
     if(ieee_is_nan(expected(i)))then
       call require(ieee_is_nan(a(i)),'cross vector NaN mask '//name);nans=nans+1
     else
       call require(ieee_is_finite(a(i)),'cross vector nonfinite '//name)
       error=max(error,abs(a(i)-expected(i))/(1+abs(expected(i))))
     end if
   end do
   if(error>2.e-7_dp.or.(present(exact).and.error/=0))then
     print *,'case',c,family,k,scale,algorithm,rank,outputs,workflow,seed,weight_mode,trim(name),error
     call require(.false.,'cross vector mismatch')
   end if
   maximum=max(maximum,error);groups=groups+1
 end subroutine
 subroutine smoke()
   type(pls_regression)::reg
   type(pls_svd)::svd
   real(dp)::data(8,2),target(8),w(8)
   do i=1,8
     data(i,:)=[real(i,dp),sin(real(i,dp))]
   end do
   target=2*data(:,1)-data(:,2);w=1;w(1)=0
   reg%n_components=2;call reg%fit(data,target);v=reg%predict_vector(data)
   call require(maxval(abs(v-target))<1.e-10_dp,'vector PLS recovers linear target')
   call require(abs(reg%score(data,target,w)-1)<1.e-12_dp,'weighted PLS vector score')
   call require(reg%n_features_in_==2.and.reg%n_targets_==1.and.reg%training_dim_==1,'vector PLS metadata')
   svd%n_components=1;z=svd%fit_transform(data,target);a=svd%transform_y(target)
   call require(all(shape(z)==[8,1]).and.all(shape(a)==[8,1]),'vector PLSSVD transforms')
 end subroutine
 subroutine vector_guard()
   type(pls_regression)::reg
   real(dp)::data(8,2),target(8,2)
   do i=1,8;data(i,:)=[real(i,dp),sin(real(i,dp))];end do
   target(:,1)=data(:,1);target(:,2)=data(:,2);reg%n_components=1
   call reg%fit(data,target);v=reg%predict_vector(data)
 end subroutine
end program
