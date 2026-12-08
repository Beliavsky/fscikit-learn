! Internal name-generation adapters for sklearn 1.6.1 base.py / validation.py.
! See THIRD_PARTY_NOTICES.md for sklearn BSD attribution.
module sklearn_feature_name_helpers
 use sklearn_common,only:require
 implicit none
 private
 public::component_feature_names,input_feature_names
contains
 function input_feature_names(n_features,input_features)result(names)
  integer,intent(in)::n_features
  character(*),optional,intent(in)::input_features(:)
  character(:),allocatable::names(:)
  character(32)::index
  integer::i
  if(present(input_features))then
   call require(size(input_features)==n_features,'input_features length mismatch')
   names=input_features
  else
   write(index,'(i0)')max(0,n_features-1)
   allocate(character(1+len_trim(index))::names(n_features))
   do i=1,n_features
    write(index,'(i0)')i-1;names(i)='x'//trim(index)
   end do
  end if
 end function
 function component_feature_names(prefix,n_features,n_outputs,input_features)result(names)
  character(*),intent(in)::prefix
  integer,intent(in)::n_features,n_outputs
  character(*),optional,intent(in)::input_features(:)
  character(:),allocatable::names(:)
  character(32)::index
  integer::i
  if(present(input_features))call require(size(input_features)==n_features,'input_features length mismatch')
  write(index,'(i0)')max(0,n_outputs-1)
  allocate(character(len(prefix)+len_trim(index))::names(n_outputs))
  do i=1,n_outputs
   write(index,'(i0)')i-1;names(i)=prefix//trim(index)
  end do
 end function
end module
