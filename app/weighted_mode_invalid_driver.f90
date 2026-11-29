program weighted_mode_invalid_driver
  use sklearn_extmath,only:weighted_mode,weighted_mode_result
  use sklearn_common,only:dp
  implicit none
  type(weighted_mode_result)::result
  character(32)::name
  call get_command_argument(1,name)
  select case(trim(name))
  case('empty')
    result=weighted_mode([real(dp)::],1._dp)
  case('axis_vector')
    result=weighted_mode([1,2,3],1,axis=2)
  case('axis_matrix')
    result=weighted_mode(reshape([1,2,3,4],[2,2]),1,axis=-3)
  case('vector_shape')
    result=weighted_mode([1,2,3],[1,2])
  case('matrix_shape')
    result=weighted_mode(reshape([1,2,3,4,5,6],[3,2]),[1,2,3])
  case('flatten_shape')
    result=weighted_mode(reshape([1,2,3,4,5,6],[3,2]),[1,2],flatten=.true.)
  case('vector_weight_rank')
    result=weighted_mode([1,2,3],reshape([1,2,3],[3,1]))
  case('scalar_axis')
    result=weighted_mode(1,1)
  case('weight_type')
    result=weighted_mode([1,2,3],'bad')
  case('weight_rank')
    result=weighted_mode(reshape([1,2,3,4,5,6],[3,2]),reshape([1,1],[2,1,1]))
  case('input_rank')
    result=weighted_mode(reshape([1],[1,1,1]),1)
  case('flatten_axis')
    result=weighted_mode([1,2,3],1,axis=0,flatten=.true.)
  case default
    error stop 'unknown case'
  end select
  error stop 'invalid input accepted'
end program
