program label_encoding_invalid_driver
  use sklearn_preprocessing,only:label_encoder,real_label_encoder,string_label_encoder
  use sklearn_feature_extraction,only:feature_string
  use sklearn_common,only:dp
  use, intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(label_encoder)::ints
  type(real_label_encoder)::reals
  type(string_label_encoder)::strings
  type(feature_string)::unallocated_text(1)
  integer,allocatable::z(:)
  real(dp),allocatable::r(:)
  type(feature_string),allocatable::s(:)
  character(40)::name
  call get_command_argument(1,name)
  select case(trim(name))
  case('integer_unfitted')
    z=ints%transform([1])
  case('real_unfitted')
    z=reals%transform([1._dp])
  case('string_unfitted')
    z=strings%transform(['a'])
  case('integer_empty_unknown')
    call ints%fit([integer::]);z=ints%transform([1])
  case('real_empty_unknown')
    call reals%fit([real(dp)::]);z=reals%transform([1._dp])
  case('string_empty_unknown')
    call strings%fit([feature_string::]);z=strings%transform(['a'])
  case('real_unknown')
    call reals%fit([1._dp,3._dp]);z=reals%transform([2._dp])
  case('real_unknown_nan')
    call reals%fit([1._dp]);z=reals%transform([ieee_value(0._dp,ieee_quiet_nan)])
  case('string_unknown_padding')
    call strings%fit(['a']);z=strings%transform(['a '])
  case('string_unknown')
    call strings%fit(['a','c']);z=strings%transform(['b'])
  case('integer_inverse')
    call ints%fit([1,2]);z=ints%inverse_transform([-1])
  case('real_inverse')
    call reals%fit([1._dp,2._dp]);r=reals%inverse_transform([2])
  case('string_inverse')
    call strings%fit(['a','b']);s=strings%inverse_transform([2])
  case('unallocated_text')
    call strings%fit(unallocated_text)
  case default
    error stop 'unknown case'
  end select
  error stop 'invalid input accepted'
end program
