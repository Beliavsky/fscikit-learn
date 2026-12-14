program test_pls_economy
 use sklearn_common,only:dp,require
 use sklearn_cross_decomposition,only:pls_svd,pls_canonical,cca
 implicit none
 type(pls_svd)::model
 type(pls_canonical)::canonical
 type(cca)::correlation
 real(dp)::x(8,3),y(8,5),zero(8,5),eye(3,3)
 real(dp),allocatable::z(:,:),v(:,:)
 integer::i,j
 do i=1,8
  do j=1,3
   x(i,j)=sin(.31_dp*i*j)
  end do
  do j=1,5
   y(i,j)=cos(.17_dp*i*j)
  end do
 end do
 zero=0;model%n_components=3;z=model%fit_transform(x,zero)
 eye=matmul(transpose(model%x_weights_),model%x_weights_)
 do i=1,3
  eye(i,i)=eye(i,i)-1
 end do
 call require(maxval(abs(eye))<1.e-12_dp,'PLSSVD zero cross-covariance keeps orthonormal left vectors')
 eye=matmul(transpose(model%y_weights_),model%y_weights_)
 do i=1,3
  eye(i,i)=eye(i,i)-1
 end do
 call require(maxval(abs(eye))<1.e-12_dp,'PLSSVD zero right vectors remain orthonormal')
 v=model%transform_y(zero);call require(all(v==0),'constant response projects to zero')
 y=spread(x(:,1),2,5);z=model%fit_transform(x,y)
 call require(all(shape(z)==[8,3]).and.all(shape(model%y_weights_)==[5,3]),'rank-deficient PLSSVD fits all requested directions')
 model%n_components=1;z=model%fit_transform(x,x(:,1))
 call require(model%training_dim_==1.and.model%n_targets_==1,'vector target adapter remains available')
 canonical%n_components=1;canonical%algorithm='svd';z=canonical%fit_transform(x,y)
 call require(size(canonical%n_iter_)==0,'canonical SVD has no power-method iteration counts')
 correlation%n_components=1;z=correlation%fit_transform(x,y)
 call require(all(shape(correlation%x_rotations_)==[3,1]),'CCA uses legacy-cutoff economy pseudoinverse')
 print *, 'PLS economy factors, zero/deficient cross-covariance, vector response and CCA: PASS'
end program
