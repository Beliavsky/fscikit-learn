program test_lda_defaults
 use sklearn,only:dp,linear_discriminant_analysis
 use sklearn_common,only:require
 implicit none
 type(linear_discriminant_analysis)::model,explicit,regularized
 real(dp),allocatable::x(:,:),z(:,:),expected(:,:),p(:,:)
 integer,allocatable::y(:)
 integer::i,j,kind,width
 call require(model%solver=='svd','LDA constructor uses sklearn SVD default')
 call require(model%tol==1.e-4_dp.and.model%n_components==0.and..not.model%store_covariance, &
  'LDA constructor transform and covariance controls')
 do kind=1,3
  width=4;if(kind==3)width=2000
  allocate(x(24,width),y(24))
  do i=1,24
   y(i)=mod(i,3)*5-7
   do j=1,width
    x(i,j)=sin(.37_dp*i*j)+cos(.23_dp*i+j*.19_dp)+y(i)*.07_dp
   enddo
  enddo
  if(kind==2)then
   x(:,3)=x(:,1);x(:,4)=2
  endif
  model=linear_discriminant_analysis();explicit=linear_discriminant_analysis();explicit%solver='svd'
  z=model%fit_transform(x,y);expected=explicit%fit_transform(x,y)
  call require(all(shape(z)==[24,2]).and.all(z==expected),'default LDA projection equals explicit SVD')
  call require(all(model%coef_==explicit%coef_).and.all(model%intercept_==explicit%intercept_), &
   'default LDA coefficients equal explicit SVD')
  call require(.not.allocated(model%covariance_),'default LDA avoids dense feature covariance')
  p=model%predict_proba(x)
  call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'default LDA normalized probabilities')
  call require(all(model%predict(x)==explicit%predict(x)),'default LDA labels equal explicit SVD')
  deallocate(x,y)
 enddo
 allocate(x(24,3),y(24))
 do i=1,24
  y(i)=mod(i,2)
  x(i,:)=[sin(.31_dp*i),cos(.47_dp*i),sin(.83_dp*i)]
 enddo
 regularized%solver='lsqr';regularized%shrinkage=.2_dp;call regularized%fit(x,y)
 call require(allocated(regularized%coef_).and..not.allocated(regularized%scalings_), &
  'explicit LSQR remains available for shrinkage')
 print *,'LDA constructor defaults: PASS'
end program
