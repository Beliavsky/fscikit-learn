! Owned probability-list storage shared by estimator bridges (MIT).
module sklearn_probability_storage
 use sklearn_common,only:dp
 implicit none
 private
 public::multioutput_probability
 type::multioutput_probability
  integer,allocatable::classes(:)
  real(dp),allocatable::values(:,:)
 end type
end module
