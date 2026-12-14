program reference_qda_storage_driver
  use sklearn_common,only:dp,require
  use sklearn_discriminant_analysis,only:quadratic_discriminant_analysis
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  type(quadratic_discriminant_analysis)::model
  real(dp),allocatable::x(:,:),scores(:,:)
  integer::p,i,j,c
  character(32)::arg
  p=32768
  call get_command_argument(1,arg)
  if(len_trim(arg)>0)read(arg,*)p
  allocate(x(8,p))
  do j=1,p
    do i=1,8
      x(i,j)=sin(.13_dp*j)*(.1_dp*i)+cos(.07_dp*j)*(.01_dp*i*i)+sin(.21_dp*j)*(.001_dp*i*i*i)
    end do
  end do
  model%reg_param=.2_dp
  call model%fit(x,[1,1,1,1,2,2,2,2])
  call require(.not.allocated(model%covariance_).and..not.allocated(model%precision_), &
    'default QDA must avoid square covariance and precision')
  do c=1,2
    call require(all(shape(model%subspaces_(c)%rotations)==[p,4]),'wide thin rotation shape')
  end do
  scores=model%decision_function(x)
  call require(all(ieee_is_finite(scores)),'regularized wide QDA scores finite')
  write(*,*)p,size(model%subspaces_(1)%rotations,2)
  write(*,'(*(es25.16e3,1x))')scores
  write(*,'(*(es25.16e3,1x))')model%subspaces_(1)%scalings,model%subspaces_(2)%scalings
end program
