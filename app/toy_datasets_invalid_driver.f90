program toy_datasets_invalid_driver
  use sklearn_common,only:dp
  use sklearn_toy_datasets,only:load_digits
  implicit none
  real(dp),allocatable::x(:,:)
  integer,allocatable::y(:)
  integer::classes
  character(40)::arg
  call get_command_argument(1,arg);read(arg,*)classes
  call load_digits(x,y,n_class=classes)
  error stop 'invalid input accepted'
end program
