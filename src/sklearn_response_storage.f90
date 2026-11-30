! Owned native response storage shared by Pipeline and model selection (MIT).
module sklearn_response_storage
 use sklearn_common,only:dp
 use sklearn_multioutput,only:multioutput_probability,label_set
 implicit none
 private
 public::matrix_prediction
 type::matrix_prediction
  real(dp),allocatable::values(:,:)
  type(multioutput_probability),allocatable::outputs(:)
  type(label_set),allocatable::classes(:)
  integer,allocatable::array_classes(:)
  logical::vector_response=.false.
 end type
end module
