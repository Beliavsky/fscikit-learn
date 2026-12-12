program test_gp_compound
  use sklearn,only:dp,gp_kernel,compound_kernel,compound_covariance,rbf_covariance, &
    matern_covariance,white_covariance,dot_product_covariance,constant_covariance,operator(+),operator(*),operator(**)
  use sklearn_common,only:require
  implicit none
  type(gp_kernel)::children(2),blank
  type(gp_kernel),allocatable::copied(:)
  type(compound_kernel)::kernel,unallocated_kernel
  real(dp)::x(3,2),y(2,2)
  real(dp),allocatable::k(:,:,:),cross(:,:,:),diagonal(:,:),g(:,:,:,:),bounds(:,:)
  integer::i
  character(32)::mode
  x=reshape([.1_dp,.3_dp,.7_dp,.2_dp,.6_dp,.8_dp],[3,2]);y=x(:2,:)
  children=[rbf_covariance(.8_dp),white_covariance(.2_dp)]
  call get_command_argument(1,mode)
  select case(mode)
  case('unallocated');i=unallocated_kernel%n_dims();error stop 'unallocated collection accepted'
  case('empty');kernel=compound_covariance([gp_kernel::]);k=kernel%matrix(x);error stop 'empty collection accepted'
  case('empty_child');children(2)=blank;kernel=compound_covariance(children);error stop 'empty child accepted'
  case('gradient_shape');children(2)=rbf_covariance([.5_dp,.7_dp]);kernel=compound_covariance(children);g=kernel%gradient(x);error stop 'unequal gradients accepted'
  case('features');kernel=compound_covariance(children);cross=kernel%matrix(x,reshape([1._dp,2._dp],[2,1]));error stop 'wrong features accepted'
  case('mixed_bounds');children(2)=white_covariance(.2_dp,fixed=.true.);kernel=compound_covariance(children);bounds=kernel%bounds();error stop 'mixed bounds accepted'
  end select
  children(1)=children(1)%with_bounds(log(reshape([.1_dp,2._dp],[1,2])))
  kernel=compound_covariance(children);copied=kernel%children()
  children(1)=rbf_covariance(3._dp);copied(2)=white_covariance(.9_dp)
  k=kernel%matrix(x);cross=kernel%matrix(x,y);diagonal=kernel%diag(x);g=kernel%gradient(x)
  call require(all(shape(k)==[3,3,2]).and.all(shape(cross)==[3,2,2]),'stacked covariance shape')
  call require(all(shape(g)==[3,3,1,2]),'gradient axis is child-local, not total theta width')
  call require(kernel%n_dims()==2.and.all(abs(kernel%theta()-log([.8_dp,.2_dp]))<1.e-15_dp),'owned theta concatenation')
  bounds=kernel%bounds();call require(all(bounds(1,:)==log([.1_dp,2._dp])),'child bounds preserved')
  call require(all(k(:,:,1)==rbf_matrix(x)).and.k(1,1,2)==.2_dp.and.k(1,2,2)==0,'child ownership and white autocovariance')
  call require(all(cross(:,:,2)==0),'white cross covariance is zero even for matching rows')
  do i=1,3
    call require(all(diagonal(i,:)==k(i,i,:)),'stacked diagonal')
  enddo
  call require(kernel%is_stationary().and.kernel%requires_vector_input(),'stationary vector collection')
  kernel=compound_covariance([dot_product_covariance(.2_dp),rbf_covariance(.8_dp)])
  call require(.not.kernel%is_stationary(),'dot kernel makes collection nonstationary')
  blank=constant_covariance(1._dp)*dot_product_covariance()
  call require(.not.blank%is_stationary(),'compound expression stationarity')
  kernel=compound_covariance([rbf_covariance(.8_dp,fixed=.true.),white_covariance(.2_dp,fixed=.true.)])
  g=kernel%gradient(x);bounds=kernel%bounds()
  call require(size(g,3)==0.and.all(shape(bounds)==[2,0]).and.size(kernel%theta())==0,'all-fixed source parameter shapes')
  kernel=compound_covariance([constant_covariance(),white_covariance()])
  call require(.not.kernel%requires_vector_input(),'constant and white child vector-input metadata')
  blank=(constant_covariance()+white_covariance())**2
  call require(.not.blank%requires_vector_input(),'constant/white expression vector-input metadata')
  kernel=compound_covariance([gp_kernel::])
  call require(kernel%is_stationary().and..not.kernel%requires_vector_input(),'empty collection metadata identities')
  print *,'CompoundKernel: PASS'
contains
  function rbf_matrix(x)result(k)
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::k(:,:)
    type(gp_kernel)::child
    child=rbf_covariance(.8_dp);k=child%matrix(x)
  end function
end program
