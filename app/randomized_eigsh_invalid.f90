program randomized_eigsh_invalid
  use sklearn_randomized_eigsh,only:randomized_eigsh,randomized_eigsh_result
  use sklearn_common,only:dp
  implicit none
  character(32)::which
  real(dp)::a(3,3)
  type(randomized_eigsh_result)::out
  a=0;call get_command_argument(1,which)
  select case(trim(which))
  case('value');out=randomized_eigsh(a,1,selection='value')
  case('unknown');out=randomized_eigsh(a,1,selection='unknown')
  case('padding');out=randomized_eigsh(a,1,selection='module ')
  case('rectangle');out=randomized_eigsh(a(:,:2),1)
  case('components');out=randomized_eigsh(a,0)
  case('iterations');out=randomized_eigsh(a,1,n_iter=-1)
  case('oversamples');out=randomized_eigsh(a,1,n_oversamples=-1)
  case('normalizer');out=randomized_eigsh(a,1,power_iteration_normalizer='bad')
  case('seed');out=randomized_eigsh(a,1,random_state=-1)
  end select
  error stop 'invalid eigensolver input accepted'
end program
